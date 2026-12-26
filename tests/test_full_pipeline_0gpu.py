"""Comprehensive Zero-GPU End-to-End Test Suite for ConfRad4D.

Verifies without touching any GPU:
1. Real K-Radar Slim dataset & DataLoader invariants (when data/kradar_slim exists):
   - Zero NaN/Inf, exact tensor shapes, exact radar2image transformation under resize/crop + sync H-flip,
   - Radar sparse depth anchor generation, extrinsic drift stress, and 100% camera blackout stress.
2. All 7 model architectures (pointpillars_4dr, centerpoint_4dr, pruge_4dr, bevfusion_rc, rcfusion_rep, lxl_rep, confrad4d):
   - Forward + loss + backward + finite gradients on CPU.
3. Exact 0.0 reload drift for full state_dict checkpointing (scientific-experiment-workflow §2.2).
4. Exact analytical rotated 3D & BEV IoU and R40 AP evaluator verification.
5. Full GUM/VIM Table IV conformal uncertainty suite (C-SEB, Stratified C-SEB, Online-C-SEB, Bootstrap CI).
6. Static-shape opset-17 ONNX export + onnxruntime CPU numerical parity (max_abs_diff < 1e-4).
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch
import yaml

from src.datasets.kradar_dataset import (
    KRadarSlimDataset,
    apply_extrinsic_rotation,
    compute_resize_crop_matrix,
    kradar_collate_fn,
)
from src.evaluation.kradar_eval import evaluate_kradar_predictions, rotated_iou_3d_and_bev
from src.models.confrad4d import SUPPORTED_ARCHITECTURES, build_model
from src.models.heads import decode_center_predictions
from src.uncertainty.conformal import evaluate_all_uq_methods, export_conformal_table4_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KRADAR_CFG_PATH = PROJECT_ROOT / "configs" / "kradar_confrad4d.yaml"
KRADAR_DATA_ROOT = PROJECT_ROOT / "data" / "kradar_slim"


def _make_fast_cfg() -> dict:
    cfg = yaml.safe_load(KRADAR_CFG_PATH.read_text(encoding="utf-8"))
    # Keep exact K-Radar spatial grid & architecture, use small pillar cap & pretrained=False for fast CPU unit tests
    cfg["data"]["max_pillars"] = 256
    cfg["data"]["max_points_per_pillar"] = 16
    cfg["data"]["image_size"] = [192, 384]
    cfg["model"]["camera_encoder"]["backbone"] = "resnet18"
    cfg["model"]["camera_encoder"]["pretrained"] = False
    return cfg


def _make_synthetic_batch(cfg: dict, batch_size: int = 2) -> dict:
    rng = np.random.default_rng(20261215)
    p_max = cfg["data"]["max_pillars"]
    n_pts = cfg["data"]["max_points_per_pillar"]
    h_i, w_i = cfg["data"]["image_size"]
    x0, y0, z0, x1, y1, z1 = cfg["data"]["point_cloud_range"]
    vx, vy, _ = cfg["data"]["voxel_size"]
    gx, gy = int(round((x1 - x0) / vx)), int(round((y1 - y0) / vy))

    pts = np.zeros((batch_size, p_max, n_pts, 5), dtype=np.float32)
    coords = np.zeros((batch_size, p_max, 2), dtype=np.int32)
    num_pts = np.zeros((batch_size, p_max), dtype=np.int32)
    for b in range(batch_size):
        pts[b, :40, :8, 0] = rng.uniform(5.0, 50.0, size=(40, 8))
        pts[b, :40, :8, 1] = rng.uniform(-10.0, 10.0, size=(40, 8))
        pts[b, :40, :8, 2] = rng.uniform(-1.0, 2.0, size=(40, 8))
        pts[b, :40, :8, 3] = rng.uniform(0.1, 3.0, size=(40, 8))
        pts[b, :40, :8, 4] = rng.uniform(-1.5, 1.5, size=(40, 8))
        coords[b, :40, 0] = rng.integers(0, gy, size=40)
        coords[b, :40, 1] = rng.integers(0, gx, size=40)
        num_pts[b, :40] = 8

    img_01 = rng.uniform(0.0, 1.0, size=(batch_size, 3, h_i, w_i)).astype(np.float32)
    img = (img_01 - 0.5) / 0.25
    r2i = np.broadcast_to(
        np.array(
            [
                [w_i * 0.5, -300.0, 0.0, 200.0],
                [h_i * 0.5, 0.0, -300.0, 100.0],
                [1.0, 0.0, 0.0, 2.5],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )[None],
        (batch_size, 4, 4),
    ).copy()

    gt_boxes = [
        torch.tensor([[20.0, -2.0, 0.2, 4.5, 1.9, 1.6, 0.1], [38.0, 4.0, 0.5, 8.2, 2.5, 3.1, -0.05]], dtype=torch.float32)
        for _ in range(batch_size)
    ]
    gt_labels = [torch.tensor([0, 1], dtype=torch.int64) for _ in range(batch_size)]
    depth_map = rng.uniform(5.0, 50.0, size=(batch_size, 1, h_i // 8, w_i // 8)).astype(np.float32)
    depth_mask = (rng.uniform(0.0, 1.0, size=(batch_size, 1, h_i // 8, w_i // 8)) > 0.7).astype(np.float32)

    return {
        "image": torch.from_numpy(img),
        "image_01": torch.from_numpy(img_01),
        "pillar_points": torch.from_numpy(pts),
        "pillar_coords": torch.from_numpy(coords),
        "pillar_num_pts": torch.from_numpy(num_pts),
        "num_valid_pillars": torch.full((batch_size,), 40, dtype=torch.int32),
        "radar2image": torch.from_numpy(r2i),
        "radar2image_clean": torch.from_numpy(r2i.copy()),
        "depth_map": torch.from_numpy(depth_map),
        "depth_mask": torch.from_numpy(depth_mask),
        "cam_degraded": torch.tensor([0.0, 0.8][:batch_size], dtype=torch.float32),
        "gt_boxes": gt_boxes,
        "gt_labels": gt_labels,
        "meta": [{"seq": str(i + 1), "weather": "Normal", "capture_time": "day"} for i in range(batch_size)],
    }


def test_resize_crop_and_sync_flip_projection_math() -> None:
    """Prove exact homogeneous projection invariance under resize+bottom-crop and sync BEV/image H-flip."""
    m_pix, (w_res, h_res), (cx, cy, _, _) = compute_resize_crop_matrix((720, 1280), (384, 768))
    assert (w_res, h_res) == (768, 432)
    assert (cx, cy) == (0, 48)

    r2i = np.array(
        [
            [628.0, -530.0, 9.9, 1833.0],
            [376.0, 3.3, -568.0, 1271.0],
            [1.0, 0.02, 0.007, 2.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pt = np.array([25.0, -3.5, 0.4, 1.0], dtype=np.float32)

    # Original pixel -> manual scale & bottom crop
    p_orig = r2i @ pt
    u_orig, v_orig = p_orig[0] / p_orig[2], p_orig[1] / p_orig[2]
    u_manual = u_orig * 0.6 - 0.0
    v_manual = v_orig * 0.6 - 48.0

    # Matrix-composed projection
    r2i_crop = m_pix @ r2i
    p_crop = r2i_crop @ pt
    u_mat, v_mat = p_crop[0] / p_crop[2], p_crop[1] / p_crop[2]
    assert abs(u_mat - u_manual) < 1e-4
    assert abs(v_mat - v_manual) < 1e-4

    # Synchronized H-flip: pt_flip = [x, -y, z, 1] must project to [767 - u_mat, v_mat]
    m_flip = np.array([[-1, 0, 767, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    r2i_flip = m_flip @ r2i_crop @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    pt_flip = np.array([25.0, 3.5, 0.4, 1.0], dtype=np.float32)
    pf = r2i_flip @ pt_flip
    assert abs(pf[0] / pf[2] - (767.0 - u_mat)) < 1e-4
    assert abs(pf[1] / pf[2] - v_mat) < 1e-4

    # Extrinsic drift must perturb projection non-trivially
    r2i_drift = apply_extrinsic_rotation(r2i_crop, 2.0, 1.0, 0.0)
    pd = r2i_drift @ pt
    assert abs(pd[0] / pd[2] - u_mat) > 5.0


@pytest.mark.parametrize("arch", list(SUPPORTED_ARCHITECTURES))
def test_all_architectures_forward_loss_backward_0gpu(arch: str) -> None:
    """Every baseline and ConfRad4D must pass forward + loss + backward with 0 NaN gradients on CPU."""
    cfg = _make_fast_cfg()
    batch = _make_synthetic_batch(cfg, batch_size=2)
    model = build_model(cfg, arch=arch)
    model.train()

    out = model(batch, compute_loss=True)
    loss = out["loss"]
    assert torch.isfinite(loss), f"Non-finite loss for {arch}: {loss}"
    loss.backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), f"NaN/Inf grad in {arch}.{name}"
            grad_count += 1
    assert grad_count > 0

    # Verify decoder produces clean numpy outputs
    model.eval()
    with torch.no_grad():
        ev_out = model(batch, compute_loss=False)
        decoded = decode_center_predictions(ev_out, pc_range=tuple(cfg["data"]["point_cloud_range"]), score_thresh=0.0)
    assert len(decoded) == 2
    assert decoded[0]["boxes"].shape[1] == 7
    assert decoded[0]["sigmas"].shape[1] == 4


def test_best_state_full_reload_zero_drift() -> None:
    """Mandatory scientific-experiment-workflow §2.2 check: reload full state_dict -> strictly 0.0 drift."""
    cfg = _make_fast_cfg()
    batch = _make_synthetic_batch(cfg, batch_size=2)
    m1 = build_model(cfg, arch="confrad4d").train()
    # Run 1 optimizer step to move BN running stats & weights away from init
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    m1(batch, compute_loss=True)["loss"].backward()
    opt.step()

    m1.eval()
    saved = {k: v.detach().cpu().clone() for k, v in m1.state_dict().items()}
    with torch.no_grad():
        ref = m1(batch, compute_loss=False)

    m2 = build_model(cfg, arch="confrad4d").eval()
    m2.load_state_dict(saved, strict=True)
    with torch.no_grad():
        got = m2(batch, compute_loss=False)

    for k in ("hm_logits", "reg_xy", "reg_z", "reg_dim", "reg_rot", "log_sigma", "g_r", "g_c"):
        diff = float((ref[k] - got[k]).abs().max())
        assert diff == 0.0, f"Non-zero reload drift on {k}: {diff}"


def test_rotated_iou_and_evaluator_exactness() -> None:
    """Verify exact rotated 3D/BEV IoU analytical cases & R40 AP = 100.0 on perfect predictions."""
    b0 = np.array([[20.0, 0.0, 0.0, 4.0, 4.0, 2.0, 0.0]], dtype=np.float32)
    b_rot90 = np.array([[20.0, 0.0, 0.0, 4.0, 4.0, 2.0, math.pi / 2.0]], dtype=np.float32)
    b_shift = np.array([[22.0, 0.0, 0.0, 4.0, 4.0, 2.0, 0.0]], dtype=np.float32)
    b_far = np.array([[50.0, 10.0, 0.0, 4.0, 4.0, 2.0, 0.0]], dtype=np.float32)

    i3_same, ib_same = rotated_iou_3d_and_bev(b0, b_rot90)
    assert abs(float(i3_same[0, 0]) - 1.0) < 1e-5
    assert abs(float(ib_same[0, 0]) - 1.0) < 1e-5

    i3_half, ib_half = rotated_iou_3d_and_bev(b0, b_shift)
    assert abs(float(i3_half[0, 0]) - (1.0 / 3.0)) < 1e-5
    assert abs(float(ib_half[0, 0]) - (1.0 / 3.0)) < 1e-5

    i3_far, _ = rotated_iou_3d_and_bev(b0, b_far)
    assert float(i3_far[0, 0]) == 0.0

    # Perfect predictions across 2 weather regimes must give AP = 100.0 and ATE = 0.0
    recs = []
    for i, w in enumerate(["Normal", "Heavysnow"]):
        gt = np.array([[20.0 + i, -1.0, 0.0, 4.5, 1.9, 1.5, 0.1]], dtype=np.float32)
        recs.append(
            {
                "gt_boxes": gt,
                "gt_labels": np.array([0], dtype=np.int64),
                "pred_boxes": gt.copy(),
                "pred_labels": np.array([0], dtype=np.int64),
                "pred_scores": np.array([0.95], dtype=np.float32),
                "pred_sigmas": np.array([[0.2, 0.2, 0.1, 0.05]], dtype=np.float32),
                "g_r_mean": 0.4 if w == "Normal" else 0.9,
                "meta": {"seq": str(i + 1), "weather": w, "capture_time": "day"},
            }
        )
    rep = evaluate_kradar_predictions(recs, class_names=["Sedan", "Bus or Truck"], iou_thresholds=(0.3, 0.5))
    assert rep["metrics"]["AP_3D@0.3"]["Sedan"]["total"] == 100.0
    assert rep["metrics"]["AP_3D@0.5"]["Sedan"]["ate_m"] == 0.0
    assert rep["weather_gating"]["Heavysnow"]["g_r_mean"] == 0.9


def test_gum_conformal_table4_pipeline(tmp_path: Path) -> None:
    """Verify Table IV GUM conformal suite & Return-Contract CSV schema with zero leakage."""
    rng = np.random.default_rng(20261215)
    # Use realistic calibration sample count (matching VoD/K-Radar ~1.4k-3k/fold) so disjoint
    # D_scale (30%) + D_q (70%) split has >= ~175 samples per class x distance stratum at alpha=0.05.
    n_cal, n_tst = 1500, 1000
    def _gen(n, seq_offset, scale_mult=1.0):
        gt = rng.uniform([5, -10, -1], [65, 10, 2], size=(n, 3)).astype(np.float32)
        sig = rng.uniform(0.15, 0.55, size=(n, 3)).astype(np.float32)
        err = rng.laplace(0.0, sig * scale_mult).astype(np.float32)
        return {
            "pred_xyz": gt + err,
            "gt_xyz": gt,
            "sigma_xyz": sig,
            "class_ids": rng.integers(0, 2, size=n, dtype=np.int64),
            "range_m": np.linalg.norm(gt, axis=1).astype(np.float32),
            "seq_ids": np.array([f"seq_{seq_offset + (i % 8)}" for i in range(n)]),
        }

    cal = _gen(n_cal, seq_offset=0, scale_mult=1.0)
    tst = _gen(n_tst, seq_offset=100, scale_mult=1.0)
    assert set(cal["seq_ids"]).isdisjoint(set(tst["seq_ids"]))

    rows = evaluate_all_uq_methods(cal, tst, alpha=0.05)
    by_name = {r["uq_method"]: r for r in rows}
    assert 0.91 <= by_name["Stratified_CSEB"]["emp_cov_mean"] <= 0.99
    assert by_name["Stratified_CSEB"]["vol_reduction_pct"] > 5.0

    out_csv = tmp_path / "04_conformal_uncertainty_table.csv"
    export_conformal_table4_csv(rows, out_csv)
    assert out_csv.exists() and len(out_csv.read_text().splitlines()) == len(rows) + 1


def test_static_onnx_export_and_parity_0gpu(tmp_path: Path) -> None:
    """Verify full ConfRad4D exports cleanly to static opset-17 ONNX and matches PyTorch FP32 < 1e-4."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from src.deploy.export_onnx import export_and_verify_onnx

    cfg = _make_fast_cfg()
    model = build_model(cfg, arch="confrad4d").eval()
    res = export_and_verify_onnx(model, tmp_path / "confrad4d_test.onnx", max_pillars=256, atol=1e-4)
    assert res["parity_pass"] is True
    assert res["max_abs_diff"] < 1e-4


@pytest.mark.skipif(not (KRADAR_DATA_ROOT / "sequences" / "1").exists(), reason="Real K-Radar Slim dataset not linked locally")
def test_real_kradar_dataloader_and_stress_modes() -> None:
    """Runs on CPU against REAL 34,994-frame K-Radar Slim data when present (0 GPU)."""
    cfg = yaml.safe_load(KRADAR_CFG_PATH.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    ds_train = KRadarSlimDataset(
        root=KRADAR_DATA_ROOT,
        split="train",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        augment=True,
    )
    ds_test = KRadarSlimDataset(
        root=KRADAR_DATA_ROOT,
        split="test",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        augment=False,
    )
    assert len(ds_train) == 17458
    assert len(ds_test) == 17536

    # Check sequence-disjoint conformal splits have strictly 0 sequence overlap
    ds_st = KRadarSlimDataset(root=KRADAR_DATA_ROOT, split="seq_train", augment=False)
    ds_sc = KRadarSlimDataset(root=KRADAR_DATA_ROOT, split="seq_cal", augment=False)
    ds_se = KRadarSlimDataset(root=KRADAR_DATA_ROOT, split="seq_test", augment=False)
    s_t = {r["seq"] for r in ds_st.records}
    s_c = {r["seq"] for r in ds_sc.records}
    s_e = {r["seq"] for r in ds_se.records}
    assert len(s_t & s_c) == 0 and len(s_t & s_e) == 0 and len(s_c & s_e) == 0
    assert len(s_t | s_c | s_e) == 58

    # Collate real batch & check NaN/Inf hygiene
    batch = kradar_collate_fn([ds_train[0], ds_train[500]])
    assert batch["image"].shape == (2, 3, 384, 768)
    assert batch["pillar_points"].shape == (2, dcfg["max_pillars"], dcfg["max_points_per_pillar"], 5)
    assert torch.all(torch.isfinite(batch["image"]))
    assert torch.all(torch.isfinite(batch["pillar_points"]))
    assert batch["num_valid_pillars"].min().item() > 100
    assert batch["depth_mask"].sum().item() > 50

    # Verify 100% camera blackout stress mode zeros image_01 cleanly
    ds_blackout = KRadarSlimDataset(
        root=KRADAR_DATA_ROOT,
        split="test",
        augment=False,
        stress_camera_mode="occlusion",
        stress_camera_severity=1.0,
        max_samples=4,
    )
    sb = ds_blackout[0]
    assert float(sb["image_01"].abs().max()) == 0.0
    assert float(sb["cam_degraded"]) == 1.0
