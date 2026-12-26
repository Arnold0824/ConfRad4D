#!/usr/bin/env python3
"""Clean R11 + R40 companion evaluator for K-Radar official test / seq_test (closes P1-4).
Also supports toggling spatial patch gate on/off for exact causal occlusion ablation.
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
def eval_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    pc_range: tuple[float, ...],
    use_bf16: bool,
) -> dict[str, float]:
    frame_records, gr_vals, so3_errs = [], [], []
    for batch in loader:
        bdev = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bdev, compute_loss=False)
        decoded = decode_center_predictions(
            out, pc_range=pc_range, score_thresh=0.05, topk=150, nms_iou_thresh=0.40, iou_score_alpha=0.40
        )
        gr_vals.extend(out["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy().tolist())
        if "so3_pred_deg" in out and "ext_jitter_deg" in bdev:
            so3_errs.extend((out["so3_pred_deg"].float() - bdev["ext_jitter_deg"].float()).abs().mean(dim=-1).cpu().numpy().tolist())
        for i, dec in enumerate(decoded):
            frame_records.append({
                "gt_boxes": batch["gt_boxes"][i].numpy(),
                "gt_labels": batch["gt_labels"][i].numpy(),
                "pred_boxes": dec["boxes"],
                "pred_labels": dec["labels"],
                "pred_scores": dec["scores"],
            })
    s3 = evaluate_class_subset(frame_records, 0, 0.3, "AP_3D")
    b3 = evaluate_class_subset(frame_records, 1, 0.3, "AP_3D")
    s5 = evaluate_class_subset(frame_records, 0, 0.5, "AP_3D")
    sb = evaluate_class_subset(frame_records, 0, 0.3, "AP_BEV")
    bb = evaluate_class_subset(frame_records, 1, 0.3, "AP_BEV")
    return {
        "sedan_3d_03_r11": s3["ap_r11"], "sedan_3d_03_r40": s3["ap"],
        "bus_3d_03_r11": b3["ap_r11"], "bus_3d_03_r40": b3["ap"],
        "map2_3d_03_r11": round(0.5 * (s3["ap_r11"] + b3["ap_r11"]), 3),
        "map2_3d_03_r40": round(0.5 * (s3["ap"] + b3["ap"]), 3),
        "sedan_3d_05_r11": s5["ap_r11"], "sedan_3d_05_r40": s5["ap"],
        "sedan_bev_03_r11": sb["ap_r11"], "sedan_bev_03_r40": sb["ap"],
        "bus_bev_03_r11": bb["ap_r11"], "bus_bev_03_r40": bb["ap"],
        "mean_g_r": round(float(np.mean(gr_vals)), 4) if gr_vals else 0.5,
        "so3_mae_deg": round(float(np.mean(so3_errs)), 4) if so3_errs else None,
        "num_frames": len(frame_records),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--scenarios", type=str, default="clean")
    ap.add_argument("--disable-patch-gate", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    model = build_model(cfg, arch=ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    if args.disable_patch_gate and getattr(model, "fusion", None) is not None:
        model.fusion.use_spatial_patch_gate = False
    model.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scen_map = {
        "clean": (None, None, 0.0),
        "ext_0.5deg": ((0.5, 0.5, 0.0), None, 0.0),
        "ext_1.0deg": ((1.0, 1.0, 0.0), None, 0.0),
        "ext_2.0deg": ((2.0, 2.0, 0.0), None, 0.0),
        "ext_3.0deg": ((3.0, 3.0, 0.0), None, 0.0),
        "cam_occ_25": (None, "occlusion", 0.25),
        "cam_occ_50": (None, "occlusion", 0.50),
        "cam_occ_75": (None, "occlusion", 0.75),
        "cam_occ_100": (None, "occlusion", 1.00),
    }
    rows = []
    for sc in [s.strip() for s in args.scenarios.split(",") if s.strip()]:
        ext_d, cm, cs = scen_map[sc]
        t0 = time.time()
        ds = KRadarSlimDataset(
            root=root, split=args.split,
            pc_range=dcfg["point_cloud_range"], voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]), augment=False, seed=int(ckpt.get("seed", 20261215)),
            stress_extrinsic_deg=ext_d, stress_camera_mode=cm, stress_camera_severity=cs,
        )
        if args.stride > 1:
            ds.records = ds.records[:: args.stride]
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=kradar_collate_fn, pin_memory=True)
        res = eval_split(model, loader, device, tuple(dcfg["point_cloud_range"]), use_bf16)
        row = {"tag": args.tag, "split": args.split, "stride": args.stride, "scenario": sc, "patch_gate": not args.disable_patch_gate, **res, "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print(
            f"[{args.tag} | {sc:11s}] Sedan R11={res['sedan_3d_03_r11']:5.2f} R40={res['sedan_3d_03_r40']:5.2f} | "
            f"Bus R11={res['bus_3d_03_r11']:5.2f} R40={res['bus_3d_03_r40']:5.2f} | mAP2={res['map2_3d_03_r11']:5.2f}/{res['map2_3d_03_r40']:5.2f} | "
            f"g_r={res['mean_g_r']:.4f} so3={res['so3_mae_deg']} ({row['sec']:.1f}s)",
            flush=True,
        )
        with (args.out_dir / f"{args.tag}_r11_r40.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (args.out_dir / f"{args.tag}_r11_r40.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"KRADAR_R11_R40_DONE_{args.tag}", flush=True)


if __name__ == "__main__":
    main()
