#!/usr/bin/env python3
"""Sweep score thresholds on an existing VoD val prediction ZIP using unmodified TU Delft do_eval."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_vod_stress_parallel import _eval_one_zip_worker


def filter_zip_by_score(src_zip: Path, dst_zip: Path, thr: float) -> tuple[list[str], int, int]:
    fids: list[str] = []
    empty_frames = 0
    total_boxes = 0
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        names = sorted(n for n in zin.namelist() if n.endswith(".txt"))
        for name in names:
            fid = Path(name).stem
            fids.append(fid)
            raw = zin.read(name).decode("utf-8", errors="ignore").splitlines()
            kept = []
            for line in raw:
                parts = line.strip().split()
                if len(parts) >= 16:
                    sc = float(parts[-1])
                    if thr < 0.0 or sc >= thr:
                        kept.append(line.strip())
            if not kept:
                empty_frames += 1
            total_boxes += len(kept)
            zout.writestr(name, ("\n".join(kept) + ("\n" if kept else "")).encode("utf-8"))
    return fids, empty_frames, total_boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-zip", type=Path, required=True)
    ap.add_argument("--model-tag", type=str, required=True)
    ap.add_argument("--label-dir", type=Path, default=Path("data/vod/radar_5frames/training/label_2"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--thresholds", type=str, default="-1.0,0.08,0.10,0.12,0.15,0.18,0.20")
    ap.add_argument("--cpu-workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = args.out_dir
    tmp_dir = out_dir / "thr_zips"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    label_dir = args.label_dir if args.label_dir.is_absolute() else ROOT / args.label_dir

    tasks = []
    meta_by_scen = {}
    for tok in args.thresholds.split(","):
        tok_s = tok.strip().lower()
        thr = -1.0 if tok_s in ("all", "none", "-1", "-1.0") else float(tok_s)
        stag = "th_all" if thr < 0 else f"th_{thr:.2f}"
        dst = tmp_dir / f"{args.model_tag}__{stag}.zip"
        fids, n_empty, n_boxes = filter_zip_by_score(args.src_zip, dst, thr)
        meta_by_scen[stag] = {"threshold": thr, "empty_frames": n_empty, "total_boxes": n_boxes, "num_frames": len(fids)}
        tasks.append({
            "model": args.model_tag,
            "scenario": stag,
            "zip_path": str(dst),
            "label_dir": str(label_dir),
            "fids": fids,
            "val_loss": None,
            "g_r_mean": None,
            "g_c_mean": None,
            "so3_mae_deg": None,
        })

    rows = []
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        futs = [ex.submit(_eval_one_zip_worker, t) for t in tasks]
        for fu in as_completed(futs):
            r = fu.result()
            r.update(meta_by_scen[r["scenario"]])
            rows.append(r)
            print(
                f"  [THR] {r['model']} {r['scenario']:8s} | EAA R11={r['eaa_r11_map3d']:.2f} R40={r['eaa_r40_map3d']:.2f} "
                f"(Car={r['eaa_r40_car']:.2f} Ped={r['eaa_r40_ped']:.2f} Cyc={r['eaa_r40_cyc']:.2f}) | "
                f"DC R40={r['dc_r40_map3d']:.2f} | empty={r['empty_frames']} boxes={r['total_boxes']}",
                flush=True,
            )

    rows.sort(key=lambda x: x["threshold"])
    stem = f"{args.model_tag}_thr_sweep_r11_r40"
    (out_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2))
    with (out_dir / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"ALL_DONE_{stem}", flush=True)


if __name__ == "__main__":
    main()
