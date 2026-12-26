#!/usr/bin/env python3
"""Fast K-Radar seq_test stress-curve evaluator (Total AP_3D@0.3 + AP_BEV@0.3, R11+R40, g_r_mean).

Skips 7-weather x 2-tod x 2-IoU nested Shapely loops to run ~8x faster than eval.py
for Figure 4 un-gated baseline curves (BEVFusion-RC vs ConfRad4D under drift & occlusion).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import move_batch_to_device
from src.datasets.kradar_dataset import KRadarSlimDataset, kradar_collate_fn
from src.evaluation.kradar_eval import evaluate_class_subset
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions


@torch.no_grad()
def _eval_fast_once(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    pc_range: tuple[float, ...],
    use_bf16: bool,
    class_names: list[str],
) -> dict[str, float]:
    frame_records = []
    g_r_vals = []
    for batch in loader:
        bdev = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bdev, compute_loss=False)
        decoded = decode_center_predictions(
            out, pc_range=pc_range, score_thresh=0.05, topk=150, nms_iou_thresh=0.40, iou_score_alpha=0.40
        )
        gr_b = out["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy()
        g_r_vals.extend(gr_b.tolist())
        for i, dec in enumerate(decoded):
            frame_records.append(
                {
                    "gt_boxes": batch["gt_boxes"][i].numpy(),
                    "gt_labels": batch["gt_labels"][i].numpy(),
                    "pred_boxes": dec["boxes"],
                    "pred_labels": dec["labels"],
                    "pred_scores": dec["scores"],
                }
            )
    s_3d = evaluate_class_subset(frame_records, 0, 0.3, "AP_3D")
    b_3d = evaluate_class_subset(frame_records, 1, 0.3, "AP_3D")
    s_bev = evaluate_class_subset(frame_records, 0, 0.3, "AP_BEV")
    b_bev = evaluate_class_subset(frame_records, 1, 0.3, "AP_BEV")
    return {
        "sedan_ap3d_03_r40": s_3d["ap"],
        "sedan_ap3d_03_r11": s_3d["ap_r11"],
        "bus_ap3d_03_r40": b_3d["ap"],
        "bus_ap3d_03_r11": b_3d["ap_r11"],
        "map2_ap3d_03_r40": round(0.5 * (s_3d["ap"] + b_3d["ap"]), 3),
        "map2_ap3d_03_r11": round(0.5 * (s_3d["ap_r11"] + b_3d["ap_r11"]), 3),
        "sedan_bev_03_r40": s_bev["ap"],
        "bus_bev_03_r40": b_bev["ap"],
        "mean_g_r": round(float(np.mean(g_r_vals)), 4) if g_r_vals else 0.5,
        "num_frames": len(frame_records),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--split", type=str, default="seq_test")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    arch = ckpt["arch"]
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    model = build_model(cfg, arch=arch).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("clean", None, None, 0.0),
        ("ext_0.5deg", (0.5, 0.5, 0.0), None, 0.0),
        ("ext_1.0deg", (1.0, 1.0, 0.0), None, 0.0),
        ("ext_2.0deg", (2.0, 2.0, 0.0), None, 0.0),
        ("ext_3.0deg", (3.0, 3.0, 0.0), None, 0.0),
        ("cam_occ_25", None, "occlusion", 0.25),
        ("cam_occ_50", None, "occlusion", 0.50),
        ("cam_occ_75", None, "occlusion", 0.75),
        ("cam_occ_100", None, "occlusion", 1.00),
    ]
    rows = []
    for stag, ext_deg, cam_mode, cam_sev in scenarios:
        t0 = time.time()
        ds = KRadarSlimDataset(
            root=root, split=args.split,
            pc_range=dcfg["point_cloud_range"], voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]), augment=False, seed=int(ckpt.get("seed", 20261215)),
            stress_extrinsic_deg=ext_deg, stress_camera_mode=cam_mode, stress_camera_severity=cam_sev,
        )
        if args.stride > 1:
            ds.records = ds.records[:: args.stride]
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=kradar_collate_fn, pin_memory=True,
        )
        res = _eval_fast_once(model, loader, device, tuple(dcfg["point_cloud_range"]), use_bf16, list(dcfg["classes"]))
        dt_s = time.time() - t0
        row = {"tag": args.tag, "arch": arch, "scenario": stag, **res, "sec": round(dt_s, 1)}
        rows.append(row)
        print(
            f"[{args.tag} | {stag:12s}] Sedan R40={res['sedan_ap3d_03_r40']:5.2f} (R11={res['sedan_ap3d_03_r11']:5.2f}) | "
            f"Bus R40={res['bus_ap3d_03_r40']:5.2f} | mAP2={res['map2_ap3d_03_r40']:5.2f} | g_r={res['mean_g_r']:.4f} ({dt_s:.1f}s)",
            flush=True,
        )
        with (args.out_dir / f"{args.tag}_stress_fast.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (args.out_dir / f"{args.tag}_stress_fast.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("KRADAR_STRESS_FAST_DONE", flush=True)


if __name__ == "__main__":
    main()
