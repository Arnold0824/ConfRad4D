#!/usr/bin/env python3
"""Run unmodified TU Delft kitti_official_evaluate.do_eval on a VoD detection ZIP.

Reports BOTH official R11 (returned by TU Delft evaluate.py) AND official R40
(computed inside the same unmodified do_eval call) for EAA (custom_method=0)
and DC (custom_method=3), both 3D and BEV.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.official_vod_eval.kitti_official_evaluate import do_eval


def read_kitti_labels(folder: Path, ids: list[int]) -> list[dict[str, np.ndarray]]:
    annos = []
    for fid in ids:
        fp = folder / f"{fid:05d}.txt"
        with fp.open("r", encoding="utf-8") as f:
            lines = [ln.strip().split() for ln in f if ln.strip()]
        if not lines:
            annos.append(
                {
                    "name": np.array([]),
                    "truncated": np.array([]),
                    "occluded": np.array([]),
                    "alpha": np.array([]),
                    "bbox": np.zeros((0, 4), dtype=np.float64),
                    "dimensions": np.zeros((0, 3), dtype=np.float64),
                    "location": np.zeros((0, 3), dtype=np.float64),
                    "rotation_y": np.array([]),
                    "score": np.array([]),
                }
            )
            continue
        names = np.array([x[0] for x in lines])
        trunc = np.array([float(x[1]) for x in lines], dtype=np.float64)
        occl = np.array([int(float(x[2])) for x in lines], dtype=np.int64)
        alpha = np.array([float(x[3]) for x in lines], dtype=np.float64)
        bbox = np.array([[float(x[4]), float(x[5]), float(x[6]), float(x[7])] for x in lines], dtype=np.float64)
        # KITTI label_2: h(8), w(9), l(10) -> TU Delft kitti_official_evaluate expects [l, h, w]
        dims = np.array([[float(x[10]), float(x[8]), float(x[9])] for x in lines], dtype=np.float64)
        locs = np.array([[float(x[11]), float(x[12]), float(x[13])] for x in lines], dtype=np.float64)
        ry = np.array([float(x[14]) for x in lines], dtype=np.float64)
        sc = np.array([float(x[15]) if len(x) > 15 else 1.0 for x in lines], dtype=np.float64)
        annos.append(
            {
                "name": names,
                "truncated": trunc,
                "occluded": occl,
                "alpha": alpha,
                "bbox": bbox,
                "dimensions": dims,
                "location": locs,
                "rotation_y": ry,
                "score": sc,
            }
        )
    return annos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-zip", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, default=Path("data/vod/radar_5frames/training/label_2"))
    ap.add_argument("--split-file", type=Path, default=Path("data/vod/radar_5frames/ImageSets/val.txt"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--score-thresh", type=float, default=-1.0)
    args = ap.parse_args()

    ids = [int(x.strip()) for x in args.split_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    tmp_dir = Path(tempfile.mkdtemp(prefix="official_vod_"))
    try:
        with zipfile.ZipFile(args.det_zip, "r") as zf:
            zf.extractall(tmp_dir)
        gt = read_kitti_labels(args.label_dir, ids)
        dt = read_kitti_labels(tmp_dir, ids)
        if args.score_thresh > 0.0:
            for a in dt:
                keep = a["score"] >= args.score_thresh
                for k in list(a.keys()):
                    a[k] = a[k][keep]

        # Exact min_overlaps from TU Delft kitti_official_evaluate.get_official_eval_result
        overlap_0_7 = np.array(
            [[0.7, 0.5, 0.5, 0.7, 0.5, 0.7], [0.7, 0.5, 0.5, 0.7, 0.5, 0.7], [0.7, 0.5, 0.5, 0.7, 0.5, 0.7]]
        )
        overlap_0_5 = np.array(
            [[0.7, 0.5, 0.5, 0.7, 0.5, 0.5], [0.5, 0.25, 0.25, 0.5, 0.25, 0.5], [0.5, 0.25, 0.25, 0.5, 0.25, 0.5]]
        )
        min_overlaps = np.stack([overlap_0_7, overlap_0_5], axis=0)[:, :, [0, 1, 2]]
        cls_names = ["Car", "Pedestrian", "Cyclist"]

        report: dict = {"det_zip": str(args.det_zip), "num_frames": len(ids), "score_thresh": args.score_thresh}
        for region, cm in [("EAA", 0), ("DC", 3)]:
            _, mbev, m3d, _, _, mbev_r40, m3d_r40, _ = do_eval(
                gt, dt, [0, 1, 2], min_overlaps, compute_aos=False, custom_method=cm
            )
            r11_3d = {c: float(m3d[j, 0, 1]) for j, c in enumerate(cls_names)}
            r11_bev = {c: float(mbev[j, 0, 1]) for j, c in enumerate(cls_names)}
            r40_3d = {c: float(m3d_r40[j, 0, 1]) for j, c in enumerate(cls_names)}
            r40_bev = {c: float(mbev_r40[j, 0, 1]) for j, c in enumerate(cls_names)}
            report[region] = {
                "R11": {
                    "3D": r11_3d,
                    "BEV": r11_bev,
                    "mAP_3D": float(np.mean(list(r11_3d.values()))),
                    "mAP_BEV": float(np.mean(list(r11_bev.values()))),
                },
                "R40": {
                    "3D": r40_3d,
                    "BEV": r40_bev,
                    "mAP_3D": float(np.mean(list(r40_3d.values()))),
                    "mAP_BEV": float(np.mean(list(r40_bev.values()))),
                },
            }
            print(
                f"[{region}] R11 3D={report[region]['R11']['mAP_3D']:.2f} "
                f"({r11_3d['Car']:.2f}/{r11_3d['Pedestrian']:.2f}/{r11_3d['Cyclist']:.2f}) "
                f"BEV={report[region]['R11']['mAP_BEV']:.2f} | "
                f"R40 3D={report[region]['R40']['mAP_3D']:.2f} "
                f"({r40_3d['Car']:.2f}/{r40_3d['Pedestrian']:.2f}/{r40_3d['Cyclist']:.2f}) "
                f"BEV={report[region]['R40']['mAP_BEV']:.2f}",
                flush=True,
            )

        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"SAVED {args.out_json}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
