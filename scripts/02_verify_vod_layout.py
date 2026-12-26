#!/usr/bin/env python3
"""Phase 0.5 Forensic Audit for View-of-Delft (VoD) Dataset Layout & Zero-Leakage Check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify VoD 5-frame radar + camera layout.")
    parser.add_argument("--root", type=Path, required=True, help="Path to data/vod/radar_5frames")
    parser.add_argument("--out", type=Path, default=Path("experiments/phase0_vod_audit.json"))
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"[ERROR] VoD directory not found: {args.root}")

    imgsets = args.root / "ImageSets"
    train_ids = set(read_ids(imgsets / "train.txt"))
    val_ids = set(read_ids(imgsets / "val.txt"))
    test_ids = set(read_ids(imgsets / "test.txt"))

    train_val_overlap = sorted(train_ids & val_ids)
    train_test_overlap = sorted(train_ids & test_ids)
    val_test_overlap = sorted(val_ids & test_ids)

    tr_dir = args.root / "training"
    te_dir = args.root / "testing"

    counts = {
        "train_split_ids": len(train_ids),
        "val_split_ids": len(val_ids),
        "test_split_ids": len(test_ids),
        "training_radar_bins": len(list((tr_dir / "velodyne").glob("*.bin"))) if (tr_dir / "velodyne").exists() else 0,
        "training_images": len(list((tr_dir / "image_2").glob("*"))) if (tr_dir / "image_2").exists() else 0,
        "training_calibs": len(list((tr_dir / "calib").glob("*.txt"))) if (tr_dir / "calib").exists() else 0,
        "training_labels": len(list((tr_dir / "label_2").glob("*.txt"))) if (tr_dir / "label_2").exists() else 0,
        "testing_radar_bins": len(list((te_dir / "velodyne").glob("*.bin"))) if (te_dir / "velodyne").exists() else 0,
        "testing_images": len(list((te_dir / "image_2").glob("*"))) if (te_dir / "image_2").exists() else 0,
    }

    gate_pass = (
        len(train_val_overlap) == 0
        and len(train_test_overlap) == 0
        and len(val_test_overlap) == 0
        and counts["train_split_ids"] >= 5000
        and counts["val_split_ids"] >= 1200
        and counts["training_radar_bins"] >= counts["train_split_ids"] + counts["val_split_ids"]
        and counts["training_images"] >= counts["train_split_ids"] + counts["val_split_ids"]
    )

    report = {
        "dataset": "View-of-Delft (radar_5frames)",
        "root": str(args.root.resolve()),
        "counts": counts,
        "overlaps": {
            "train_val": len(train_val_overlap),
            "train_test": len(train_test_overlap),
            "val_test": len(val_test_overlap),
        },
        "gate05_pass": gate_pass,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not gate_pass:
        raise SystemExit("[GATE 0.5 FAILED] VoD layout incomplete or split overlap detected.")


if __name__ == "__main__":
    main()
