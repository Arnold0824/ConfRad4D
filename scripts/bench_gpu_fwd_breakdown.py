#!/usr/bin/env python3
"""Decomposed B=1 latency benchmark: pure GPU neural forward vs Python CPU Rotated-NMS decode vs UG-Vernier S2."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train import move_batch_to_device
from scripts.train_z_refiner import unpack_pillar_points_to_raw
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions
from src.models.z_refiner import UGVernierRefiner
from src.models.z_refiner_v2 import UGVernierRefinerV2


def _count_params_m(m: torch.nn.Module | None) -> float:
    return 0.0 if m is None else sum(p.numel() for p in m.parameters()) / 1e6


def bench_one(
    name: str,
    s1_ckpt_path: Path,
    s2_ckpt_path: Path | None,
    device: torch.device,
    use_bf16: bool,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    ckpt = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = ROOT / root

    model = build_model(cfg, arch=ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    pc_range = tuple(float(v) for v in dcfg["point_cloud_range"])

    refiner = None
    refiner_kind = "none"
    if s2_ckpt_path is not None:
        r_ckpt = torch.load(s2_ckpt_path, map_location="cpu", weights_only=False)
        if "refiner_v2_state" in r_ckpt:
            refiner_kind = "ug_vernier_v2"
            refiner = UGVernierRefinerV2(
                img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
                bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
                in_point_ch=int(dcfg.get("in_point_ch", 7)),
                num_classes=3,
                pc_range=pc_range,
                img_hw=tuple(dcfg["image_size"]),
                depth_max_m=pc_range[3],
            ).to(device)
            refiner.load_state_dict(r_ckpt["refiner_v2_state"], strict=True)
        else:
            refiner_kind = "ug_vernier_v1"
            refiner = UGVernierRefiner(
                img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
                bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
                in_point_ch=int(dcfg.get("in_point_ch", 7)),
                num_classes=3,
                pc_range=pc_range,
                img_hw=tuple(dcfg["image_size"]),
                depth_max_m=pc_range[3],
            ).to(device)
            refiner.load_state_dict(r_ckpt["refiner_state"], strict=True)
        refiner.eval()

    ds = VoDDataset(
        root=root,
        split="val",
        pc_range=pc_range,
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        in_point_ch=int(dcfg.get("in_point_ch", 7)),
        depth_stride=int(dcfg.get("depth_stride", 4)),
        augment=False,
    )
    n_pool = min(32, len(ds))
    batches = [move_batch_to_device(kradar_collate_fn([ds[i]]), device) for i in range(n_pool)]

    def _run_s1_gpu(bd: dict[str, Any]) -> dict[str, Any]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if refiner is None:
                return model(bd, compute_loss=False)
            # Run exact Stage-1 forward capturing intermediate tensors for UG-Vernier
            if hasattr(model, "forward_features"):
                return model.forward_features(bd)
            return model(bd, compute_loss=False)

    # Pre-cache Stage-1 outputs + decoded boxes for clean isolated timing of each stage
    s1_fwd_ms, py_nms_ms, aabb_nms_ms, s2_gpu_ms = [], [], [], []
    cached_s2_inputs = []
    with torch.no_grad():
        for i in range(n_pool):
            bd = batches[i]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bd, compute_loss=False)
            dec = decode_center_predictions(
                out,
                pc_range=pc_range,
                score_thresh=0.05,
                topk=150,
                nms_iou_thresh=0.40,
                iou_score_alpha=0.40,
                use_rotated_nms=True,
            )[0]
            if refiner is not None:
                from scripts.train_z_refiner import extract_stage1_features
                s1_out = extract_stage1_features(
                    model, bd, use_bf16=use_bf16, score_thresh=0.05, topk=150,
                    nms_iou_thresh=0.40, iou_score_alpha=0.40, use_rotated_nms=True,
                )
                raw_pts, pt_mask = unpack_pillar_points_to_raw(bd["pillar_points"], bd["pillar_num_pts"], max_pts=3200)
                cached_s2_inputs.append((s1_out, raw_pts, pt_mask, dec))
            else:
                cached_s2_inputs.append((out, None, None, dec))

        # 1. Warmup + time pure Stage-1 GPU forward (zero CPU decode!)
        for i in range(warmup):
            _ = _run_s1_gpu(batches[i % n_pool])
        torch.cuda.synchronize()
        for i in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = _run_s1_gpu(batches[i % n_pool])
            e1.record()
            torch.cuda.synchronize()
            s1_fwd_ms.append(float(e0.elapsed_time(e1)))

        # 2. Time pure Stage-2 UG-Vernier GPU forward (zero CPU decode!)
        if refiner is not None:
            for i in range(warmup):
                s1_out, raw_pts, pt_mask, dec = cached_s2_inputs[i % n_pool]
                if len(dec["boxes"]) > 0:
                    _ = refiner(
                        proposals=torch.from_numpy(dec["boxes"][None]).to(device),
                        prop_labels=torch.from_numpy(dec["labels"][None]).to(device),
                        prop_scores=torch.from_numpy(dec["scores"][None]).to(device),
                        prop_sigmas=torch.from_numpy(dec["sigmas"][None]).to(device),
                        raw_points=raw_pts,
                        pt_mask=pt_mask,
                        f_img=s1_out["f_img"],
                        q_cam=s1_out["q_cam"],
                        pred_depth=s1_out["pred_depth"],
                        depth_logits=s1_out["depth_logits"],
                        f_bev=s1_out["f_bev"],
                        radar2image=s1_out["r2i_corr"],
                    )
            torch.cuda.synchronize()
            for i in range(iters):
                s1_out, raw_pts, pt_mask, dec = cached_s2_inputs[i % n_pool]
                if len(dec["boxes"]) == 0:
                    s2_gpu_ms.append(0.0)
                    continue
                pb = torch.from_numpy(dec["boxes"][None]).to(device)
                pl = torch.from_numpy(dec["labels"][None]).to(device)
                ps = torch.from_numpy(dec["scores"][None]).to(device)
                pg = torch.from_numpy(dec["sigmas"][None]).to(device)
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = refiner(
                    proposals=pb,
                    prop_labels=pl,
                    prop_scores=ps,
                    prop_sigmas=pg,
                    raw_points=raw_pts,
                    pt_mask=pt_mask,
                    f_img=s1_out["f_img"],
                    q_cam=s1_out["q_cam"],
                    pred_depth=s1_out["pred_depth"],
                    depth_logits=s1_out["depth_logits"],
                    f_bev=s1_out["f_bev"],
                    radar2image=s1_out["r2i_corr"],
                )
                e1.record()
                torch.cuda.synchronize()
                s2_gpu_ms.append(float(e0.elapsed_time(e1)))
        else:
            s2_gpu_ms = [0.0] * iters

        # 3. Time CPU decode (Rotated-NMS vs Fast AABB-NMS)
        for i in range(min(64, iters)):
            bd = batches[i % n_pool]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bd, compute_loss=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = decode_center_predictions(
                out, pc_range=pc_range, score_thresh=0.05, topk=150,
                nms_iou_thresh=0.40, iou_score_alpha=0.40, use_rotated_nms=True,
            )
            py_nms_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = decode_center_predictions(
                out, pc_range=pc_range, score_thresh=0.05, topk=150,
                nms_iou_thresh=0.40, iou_score_alpha=0.40, use_rotated_nms=False,
            )
            aabb_nms_ms.append((time.perf_counter() - t0) * 1000.0)

    s1_med = float(np.median(s1_fwd_ms))
    s2_med = float(np.median(s2_gpu_ms))
    gpu_tot = s1_med + s2_med
    rot_nms_med = float(np.median(py_nms_ms))
    aabb_nms_med = float(np.median(aabb_nms_ms))
    e2e_rot = gpu_tot + rot_nms_med
    e2e_aabb = gpu_tot + aabb_nms_med
    p_s1 = _count_params_m(model)
    p_s2 = _count_params_m(refiner)
    row = {
        "model": name,
        "precision": "bf16" if use_bf16 else "fp32",
        "params_total_M": round(p_s1 + p_s2, 3),
        "s1_gpu_ms": round(s1_med, 2),
        "s2_gpu_ms": round(s2_med, 2),
        "gpu_neural_total_ms": round(gpu_tot, 2),
        "gpu_neural_fps": round(1000.0 / gpu_tot, 2),
        "cpu_aabb_nms_ms": round(aabb_nms_med, 2),
        "cpu_rot_nms_ms": round(rot_nms_med, 2),
        "e2e_aabb_ms": round(e2e_aabb, 2),
        "e2e_aabb_fps": round(1000.0 / e2e_aabb, 2),
        "e2e_rot_ms": round(e2e_rot, 2),
        "e2e_rot_fps": round(1000.0 / e2e_rot, 2),
        "gpu": torch.cuda.get_device_name(device),
    }
    print(
        f"[BREAKDOWN B=1] {name:22s} ({row['precision']}) | {row['params_total_M']:6.3f}M | "
        f"GPU_Fwd={row['s1_gpu_ms']:5.2f} + S2={row['s2_gpu_ms']:4.2f} = {row['gpu_neural_total_ms']:5.2f}ms "
        f"({row['gpu_neural_fps']:6.1f} FPS) | AABB_NMS={row['cpu_aabb_nms_ms']:4.2f}ms ({row['e2e_aabb_fps']:5.1f} FPS) | "
        f"PyRot_NMS={row['cpu_rot_nms_ms']:5.2f}ms ({row['e2e_rot_fps']:4.1f} FPS)",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--spec", action="append", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in args.spec:
        parts = sp.split("|")
        name, s1 = parts[0], Path(parts[1])
        s2 = Path(parts[2]) if len(parts) > 2 and parts[2] else None
        for use_bf16 in (True, False):
            rows.append(bench_one(name, s1, s2, device, use_bf16, args.warmup, args.iters))
    (args.out_dir / "vod_gpu_fwd_breakdown_b1.json").write_text(json.dumps(rows, indent=2))
    with (args.out_dir / "vod_gpu_fwd_breakdown_b1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("ALL_DONE_GPU_FWD_BREAKDOWN", flush=True)


if __name__ == "__main__":
    main()
