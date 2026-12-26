#!/usr/bin/env python3
"""Unified Evaluator & Stress-Test Suite (Extrinsic Drift ±0..3 deg + Camera Degradation / 0..100% Blackout).

Exports:
- Full 7-weather + Day/Night + IoU=0.3/0.5 evaluation JSON
- Lightweight matched detection .npz cache for 0-GPU GUM C-SEB conformal calibration
- Return-Contract CSVs for Fig. 3b (weather gating), Fig. 4a (extrinsic drift), Fig. 4b (camera occlusion)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import run_validation
from src.datasets.kradar_dataset import KRadarSlimDataset, kradar_collate_fn
from src.models.confrad4d import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ConfRad4D checkpoint & run stress tests.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--run-extrinsic-stress", action="store_true")
    parser.add_argument("--run-camera-stress", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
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

    def _eval_once(tag: str, ext_deg=None, cam_mode=None, cam_sev: float = 0.0):
        ds = KRadarSlimDataset(
            root=root,
            split=args.split,
            pc_range=dcfg["point_cloud_range"],
            voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"],
            max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]),
            augment=False,
            seed=int(ckpt.get("seed", 20261215)),
            stress_extrinsic_deg=ext_deg,
            stress_camera_mode=cam_mode,
            stress_camera_severity=cam_sev,
            max_samples=(args.batch_size * args.max_batches) if args.max_batches else None,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0 if args.cpu else args.num_workers,
            collate_fn=kradar_collate_fn,
            pin_memory=(device.type == "cuda"),
        )
        rep, matched, vloss = run_validation(
            model,
            loader,
            device,
            pc_range=tuple(dcfg["point_cloud_range"]),
            class_names=list(dcfg["classes"]),
            use_bf16=use_bf16,
            max_batches=args.max_batches,
        )
        rep["tag"] = tag
        rep["arch"] = arch
        rep["val_loss"] = round(vloss, 5)
        (args.out_dir / f"eval_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        np.savez_compressed(args.out_dir / f"matched_{tag}.npz", **matched)
        return rep

    # 1. Clean evaluation
    clean_rep = _eval_once(f"{args.split}_clean")
    print(f"[CLEAN {args.split}] AP_3D@0.3 mAP2={clean_rep['metrics']['AP_3D@0.3']['mAP_2cls']:.2f}")

    # Export Fig. 3b weather modality gating CSV
    if "weather_gating" in clean_rep:
        with (args.out_dir / "06_weather_modality_gating.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "weather", "g_r_mean", "g_c_mean", "n_frames"])
            w.writeheader()
            for wname, vals in clean_rep["weather_gating"].items():
                w.writerow({"method": arch, "weather": wname, **vals})

    # 2. Extrinsic vibration drift stress test (±0..3 deg)
    if args.run_extrinsic_stress:
        rows = []
        for deg in cfg["evaluation"].get("extrinsic_stress_deg", [0.0, 0.5, 1.0, 2.0, 3.0]):
            rep = clean_rep if deg == 0.0 else _eval_once(f"ext_yaw_pitch_{deg:.1f}deg", ext_deg=(deg, deg, 0.0))
            rows.append(
                {
                    "method": arch,
                    "drift_deg": deg,
                    "sedan_ap3d_03": rep["metrics"]["AP_3D@0.3"][dcfg["classes"][0]]["total"],
                    "map2_ap3d_03": rep["metrics"]["AP_3D@0.3"]["mAP_2cls"],
                }
            )
        with (args.out_dir / "07_extrinsic_drift_stress.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "drift_deg", "sedan_ap3d_03", "map2_ap3d_03"])
            w.writeheader()
            w.writerows(rows)

    # 3. Camera occlusion / blackout stress test (0%..100%)
    if args.run_camera_stress:
        rows = []
        for occ in [0.0, 0.25, 0.50, 0.75, 1.0]:
            rep = clean_rep if occ == 0.0 else _eval_once(f"cam_occ_{int(occ*100)}pct", cam_mode="occlusion", cam_sev=occ)
            g_r_all = np.mean([v["g_r_mean"] for v in rep.get("weather_gating", {}).values()]) if rep.get("weather_gating") else 0.5
            rows.append(
                {
                    "method": arch,
                    "occlusion_ratio": occ,
                    "sedan_ap3d_03": rep["metrics"]["AP_3D@0.3"][dcfg["classes"][0]]["total"],
                    "map2_ap3d_03": rep["metrics"]["AP_3D@0.3"]["mAP_2cls"],
                    "mean_g_r": round(float(g_r_all), 4),
                }
            )
        with (args.out_dir / "08_camera_degradation_stress.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "occlusion_ratio", "sedan_ap3d_03", "map2_ap3d_03", "mean_g_r"])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
