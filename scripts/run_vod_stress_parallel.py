#!/usr/bin/env python3
"""Ultra-Fast Parallel Official TU Delft do_eval Stress Suite on VoD val (1,296 frames).

Stage 1 (GPU): Runs inference once per (model, scenario) and dumps lightweight KITTI-format ZIP
               plus exact g_r_mean, so3_mae_deg, val_loss (~15-25s/scenario).
Stage 2 (CPU): Runs unmodified TU Delft kitti_official_evaluate.do_eval (R11 + R40, EAA + DC)
               in parallel via ProcessPoolExecutor(max_workers=10) -> ~25x faster than serial!
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.official_vod_eval.kitti_official_evaluate import do_eval
from scripts.train import move_batch_to_device
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.vod_eval import VOD_CLASSES, radar_boxes_to_kitti_camera_lines, write_vod_submission_zip
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions


def _lines_to_kitti_anno(lines: list[str]) -> dict[str, np.ndarray]:
    if not lines:
        return {
            "name": np.array([]), "truncated": np.array([]), "occluded": np.array([]),
            "alpha": np.array([]), "bbox": np.zeros((0, 4), dtype=np.float64),
            "dimensions": np.zeros((0, 3), dtype=np.float64), "location": np.zeros((0, 3), dtype=np.float64),
            "rotation_y": np.array([]), "score": np.array([]),
        }
    parts = [ln.strip().split() for ln in lines if ln.strip()]
    return {
        "name": np.array([x[0] for x in parts]),
        "truncated": np.array([float(x[1]) for x in parts], dtype=np.float64),
        "occluded": np.array([int(float(x[2])) for x in parts], dtype=np.int64),
        "alpha": np.array([float(x[3]) for x in parts], dtype=np.float64),
        "bbox": np.array([[float(x[4]), float(x[5]), float(x[6]), float(x[7])] for x in parts], dtype=np.float64),
        "dimensions": np.array([[float(x[10]), float(x[8]), float(x[9])] for x in parts], dtype=np.float64),
        "location": np.array([[float(x[11]), float(x[12]), float(x[13])] for x in parts], dtype=np.float64),
        "rotation_y": np.array([float(x[14]) for x in parts], dtype=np.float64),
        "score": np.array([float(x[15]) if len(x) > 15 else 1.0 for x in parts], dtype=np.float64),
    }


def _eval_one_zip_worker(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    t0 = time.time()
    zip_path = Path(task["zip_path"])
    label_dir = Path(task["label_dir"])
    fids = task["fids"]

    gt_annos, dt_annos = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for fid in fids:
            fp = label_dir / f"{fid}.txt"
            gt_lines = fp.read_text(encoding="utf-8").splitlines() if fp.exists() else []
            gt_annos.append(_lines_to_kitti_anno(gt_lines))
            dt_lines = zf.read(f"{fid}.txt").decode("utf-8").splitlines()
            dt_annos.append(_lines_to_kitti_anno(dt_lines))

    overlap_0_7 = np.array([[0.7, 0.5, 0.5], [0.7, 0.5, 0.5], [0.7, 0.5, 0.5]])
    overlap_0_5 = np.array([[0.7, 0.5, 0.5], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]])
    min_ov = np.stack([overlap_0_7, overlap_0_5], axis=0)
    row = {
        "model": task["model"],
        "scenario": task["scenario"],
        "val_loss": task["val_loss"],
        "g_r_mean": task["g_r_mean"],
        "g_c_mean": task["g_c_mean"],
        "so3_mae_deg": task["so3_mae_deg"],
    }
    for reg, cm in (("eaa", 0), ("dc", 3)):
        _, mbev11, m3d11, _, _, mbev40, m3d40, _ = do_eval(
            gt_annos, dt_annos, [0, 1, 2], min_ov, compute_aos=False, custom_method=cm
        )
        row[f"{reg}_r11_map3d"] = round(float(np.mean(m3d11[:, 0, 1])), 3)
        row[f"{reg}_r40_map3d"] = round(float(np.mean(m3d40[:, 0, 1])), 3)
        row[f"{reg}_r11_bev"] = round(float(np.mean(mbev11[:, 0, 1])), 3)
        row[f"{reg}_r40_bev"] = round(float(np.mean(mbev40[:, 0, 1])), 3)
        for j, cn in enumerate(("car", "ped", "cyc")):
            row[f"{reg}_r11_{cn}"] = round(float(m3d11[j, 0, 1]), 3)
            row[f"{reg}_r40_{cn}"] = round(float(m3d40[j, 0, 1]), 3)
    row["eval_sec"] = round(time.time() - t0, 1)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/vod_stress_official"))
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--eval-workers", "--cpu-workers", dest="eval_workers", type=int, default=8)
    ap.add_argument("--models", nargs="*", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = args.out_dir / "zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    models = [tuple(item.split("=", 1)) for item in args.models]
    scenarios = [
        ("clean", None, None, 0.0),
        ("ext_1.0deg", (1.0, 1.0, 0.0), None, 0.0),
        ("ext_2.0deg", (2.0, 2.0, 0.0), None, 0.0),
        ("ext_3.0deg", (3.0, 3.0, 0.0), None, 0.0),
        ("cam_blackout_100", None, "blackout", 1.0),
    ]

    # Stage 1: Fast GPU inference dumps
    tasks = []
    for mtag, ckpt_path in models:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["cfg"]
        arch = ckpt["arch"]
        dcfg = cfg["data"]
        root = Path(dcfg["root"])
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        label_dir = root / "training" / "label_2"
        model = build_model(cfg, arch=arch).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        print(f"[GPU DUMP] {mtag} ({arch})", flush=True)

        for stag, ext_deg, cam_mode, cam_sev in scenarios:
            t0 = time.time()
            zpath = zip_dir / f"{mtag}__{stag}.zip"
            meta_p = zip_dir / f"{mtag}__{stag}.json"
            if zpath.exists() and meta_p.exists():
                tasks.append(json.loads(meta_p.read_text(encoding="utf-8")))
                print(f"  [CACHED] {mtag} | {stag}", flush=True)
                continue
            ds = VoDDataset(
                root=root, split="val",
                pc_range=dcfg["point_cloud_range"], voxel_size=dcfg["voxel_size"],
                max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"],
                image_size=tuple(dcfg["image_size"]), augment=False, seed=int(ckpt.get("seed", 20261215)),
                stress_extrinsic_deg=ext_deg, stress_camera_mode=cam_mode, stress_camera_severity=cam_sev,
            )
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, collate_fn=kradar_collate_fn, pin_memory=True,
            )
            preds_by_fid: dict[str, list[str]] = {}
            fids: list[str] = []
            g_r_vals, so3_errs, losses = [], [], []
            with torch.no_grad():
                for batch in loader:
                    bdev = move_batch_to_device(batch, device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(bdev, compute_loss=True)
                    losses.append(float(out["loss"].detach().cpu()))
                    dec_list = decode_center_predictions(
                        out, pc_range=tuple(dcfg["point_cloud_range"]),
                        score_thresh=0.05, topk=150, nms_iou_thresh=0.40, iou_score_alpha=0.40,
                    )
                    g_r_vals.extend(out["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy().tolist())
                    if "so3_pred_deg" in out and "ext_jitter_deg" in batch:
                        err = (out["so3_pred_deg"].detach().float().cpu() - batch["ext_jitter_deg"].float()).abs().mean(dim=-1)
                        so3_errs.extend(err.tolist())
                    for i, dec in enumerate(dec_list):
                        meta = batch["meta"][i]
                        fid = str(meta["frame_id"])
                        fids.append(fid)
                        preds_by_fid[fid] = radar_boxes_to_kitti_camera_lines(
                            dec["boxes"], dec["labels"], dec["scores"],
                            meta["Tr_velo_to_cam"], meta["R0_rect"], meta["P2"],
                            class_names=VOD_CLASSES,
                        )
            write_vod_submission_zip(fids, preds_by_fid, zpath)
            tinfo = {
                "model": mtag, "scenario": stag, "zip_path": str(zpath), "label_dir": str(label_dir),
                "fids": fids,
                "val_loss": round(float(np.mean(losses)), 4) if losses else None,
                "g_r_mean": round(float(np.mean(g_r_vals)), 4) if g_r_vals else None,
                "g_c_mean": round(1.0 - float(np.mean(g_r_vals)), 4) if g_r_vals else None,
                "so3_mae_deg": round(float(np.mean(so3_errs)), 4) if so3_errs else None,
            }
            meta_p.write_text(json.dumps(tinfo), encoding="utf-8")
            tasks.append(tinfo)
            print(f"  [DUMPED] {mtag:18s} | {stag:16s} | g_r={tinfo['g_r_mean']} so3_mae={tinfo['so3_mae_deg']} ({time.time()-t0:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    # Stage 2: Parallel TU Delft unmodified do_eval across CPU cores!
    print(f"[CPU PARALLEL DO_EVAL] {len(tasks)} tasks across {args.eval_workers} workers...", flush=True)
    rows = []
    out_json = args.out_dir / "vod_stress_official.json"
    out_csv = args.out_dir / "vod_stress_official.csv"
    with ProcessPoolExecutor(max_workers=args.eval_workers) as ex:
        futs = [ex.submit(_eval_one_zip_worker, t) for t in tasks]
        for fu in as_completed(futs):
            row = fu.result()
            rows.append(row)
            rows.sort(key=lambda r: (r["model"], r["scenario"]))
            print(
                f"  [DONE] {row['model']:18s} | {row['scenario']:16s} | "
                f"EAA R11={row['eaa_r11_map3d']:5.2f} R40={row['eaa_r40_map3d']:5.2f} | "
                f"DC R11={row['dc_r11_map3d']:5.2f} R40={row['dc_r40_map3d']:5.2f} | "
                f"g_r={row['g_r_mean']} so3={row['so3_mae_deg']} ({row['eval_sec']}s)",
                flush=True,
            )
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("VOD_STRESS_PARALLEL_DONE", flush=True)


if __name__ == "__main__":
    main()
