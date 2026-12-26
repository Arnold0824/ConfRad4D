#!/usr/bin/env python3
"""Clean isolated B=1 end-to-end GPU latency, FPS, and parameter benchmark for VoD flagship models.

Measures real VoD val B=1 inference with torch.cuda.Event synchronization (Stage-1, Stage-2, Decode, Total)
in both bf16 and fp32 so the Q1 manuscript's accuracy-latency table is 100% apples-to-apples.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train import move_batch_to_device
from scripts.train_z_refiner import extract_stage1_features, unpack_pillar_points_to_raw
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions
from src.models.z_refiner import UGVernierRefiner
from src.models.z_refiner_v2 import UGVernierRefinerV2


def _count_params_m(m: torch.nn.Module | None) -> float:
    if m is None:
        return 0.0
    return sum(p.numel() for p in m.parameters()) / 1e6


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
    beta = 0.0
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
        beta = float(r_ckpt.get("best_beta", 0.20))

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
    # Preload 32 real val B=1 batches onto GPU so we isolate pure model+decode compute (zero dataloader I/O jitter)
    n_pool = min(32, len(ds))
    batches = [move_batch_to_device(kradar_collate_fn([ds[i]]), device) for i in range(n_pool)]

    def _step(bd: dict[str, Any]) -> tuple[float, float]:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        if refiner is None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bd, compute_loss=False)
            _ = decode_center_predictions(
                out,
                pc_range=pc_range,
                score_thresh=0.05,
                topk=150,
                nms_iou_thresh=0.40,
                iou_score_alpha=0.40,
                use_rotated_nms=True,
            )
            ev1.record()
            ev2.record()
            torch.cuda.synchronize()
            return float(ev0.elapsed_time(ev1)), 0.0

        s1_out = extract_stage1_features(
            model,
            bd,
            use_bf16=use_bf16,
            score_thresh=0.05,
            topk=150,
            nms_iou_thresh=0.40,
            iou_score_alpha=0.40,
            use_rotated_nms=True,
        )
        ev1.record()
        raw_pts, pt_mask = unpack_pillar_points_to_raw(bd["pillar_points"], bd["pillar_num_pts"], max_pts=3200)
        dec = s1_out["decoded"][0]
        m = len(dec["boxes"])
        if m > 0:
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
        ev2.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)), float(ev1.elapsed_time(ev2))

    with torch.no_grad():
        for i in range(warmup):
            _step(batches[i % n_pool])
        s1_ms_list, s2_ms_list, tot_ms_list = [], [], []
        for i in range(iters):
            s1_ms, s2_ms = _step(batches[i % n_pool])
            s1_ms_list.append(s1_ms)
            s2_ms_list.append(s2_ms)
            tot_ms_list.append(s1_ms + s2_ms)

    p_s1 = _count_params_m(model)
    p_s2 = _count_params_m(refiner)
    med_tot = float(np.median(tot_ms_list))
    mean_tot = float(np.mean(tot_ms_list))
    p95_tot = float(np.percentile(tot_ms_list, 95))
    row = {
        "model": name,
        "precision": "bf16" if use_bf16 else "fp32",
        "arch": ckpt["arch"],
        "refiner": refiner_kind,
        "params_s1_M": round(p_s1, 3),
        "params_s2_M": round(p_s2, 3),
        "params_total_M": round(p_s1 + p_s2, 3),
        "s1_median_ms": round(float(np.median(s1_ms_list)), 2),
        "s2_median_ms": round(float(np.median(s2_ms_list)), 2),
        "total_median_ms": round(med_tot, 2),
        "total_mean_ms": round(mean_tot, 2),
        "total_p95_ms": round(p95_tot, 2),
        "fps_median": round(1000.0 / med_tot, 2),
        "fps_mean": round(1000.0 / mean_tot, 2),
        "gpu": torch.cuda.get_device_name(device),
        "iters": iters,
    }
    print(
        f"[BENCH B=1] {name:24s} ({row['precision']}) | params={row['params_total_M']:6.3f}M "
        f"| S1={row['s1_median_ms']:5.2f}ms + S2={row['s2_median_ms']:5.2f}ms = {row['total_median_ms']:5.2f}ms "
        f"(p95={row['total_p95_ms']:5.2f}ms) | {row['fps_median']:6.2f} FPS",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--spec", action="append", required=True, help="name|s1_ckpt|[s2_ckpt]")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in args.spec:
        parts = sp.split("|")
        name = parts[0]
        s1 = Path(parts[1])
        s2 = Path(parts[2]) if len(parts) > 2 and parts[2] else None
        for use_bf16 in (True, False):
            rows.append(bench_one(name, s1, s2, device, use_bf16, args.warmup, args.iters))

    (args.out_dir / "vod_e2e_b1_latency.json").write_text(json.dumps(rows, indent=2))
    with (args.out_dir / "vod_e2e_b1_latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("ALL_DONE_BENCH_B1", flush=True)


if __name__ == "__main__":
    main()
