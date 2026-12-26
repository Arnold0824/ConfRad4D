#!/usr/bin/env python3
"""Phase 0 Forensic Audit & Gate 0 Calibration Alignment Check for K-Radar Slim Dataset.

Verifies (zero GPU):
1. Zero 16 TB raw bloat directories (radar_zyx_cube, radar_tesseract, os2-64, os1-128).
2. All 58 sequences have description.txt, info_calib, radar_pc_polar1p (or radar_pc),
   cam-front undistorted 1280x720 PNGs, T_params_seq, and kradar_revised_label_v2_0 / v2_1.
3. Exact 100% file alignment for every labeled frame in official resources/split/{train,test}.txt.
4. Radar point cloud tensor hygiene (float32, [x,y,z,power,doppler], 0 NaN/Inf, ROI density & Doppler stats).
5. Explicit split leakage audit:
   - Official split (train.txt vs test.txt): frame-disjoint (0 frame overlap), sequence-shared (all 58 seqs)
     for apples-to-apples comparison with RTNH / DPFT / ASF papers.
   - Strict sequence-disjoint 7-weather stratified split saved to
     resources/split/seq_disjoint_conformal.json (0 sequence overlap across train_fit / cal_holdout / test_disjoint,
     plus 5-fold sequence-disjoint CV) for zero-leakage GUM C-SEB conformal calibration.
6. Gate 0 Visual Calibration Check: renders a 12-panel contact sheet projecting 3D v2.0 GT boxes
   (Sedan & Bus or Truck) and 4D radar points onto cam-front undistorted RGB across all 7 real weather conditions.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FORBIDDEN_BLOAT_DIRS = {"radar_zyx_cube", "radar_tesseract", "os2-64", "os1-128"}
WEATHER_ORDER = ["Normal", "Overcast", "Fog", "Rain", "Sleet", "Lightsnow", "Heavysnow"]
OFFICIAL_ROI = (0.0, 72.0, -16.0, 16.0, -2.0, 7.6)
Z_OFFSET_LIDAR_TO_RADAR = 0.7


def parse_split_entries(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    entries: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        tok = line.strip()
        if not tok or "," not in tok:
            continue
        seq_id, lbl_name = tok.split(",", 1)
        entries.append((seq_id.strip(), lbl_name.strip()))
    return entries


def parse_description(desc_path: Path) -> dict[str, str]:
    if not desc_path.exists():
        return {"road_type": "unknown", "capture_time": "unknown", "weather": "Unknown"}
    text = desc_path.read_text(encoding="utf-8", errors="ignore").strip()
    parts = [p.strip() for p in text.split(",")]
    road = parts[0] if len(parts) > 0 else "unknown"
    tod = parts[1] if len(parts) > 1 else "unknown"
    raw_w = text.lower().replace(" ", "").replace("_", "")
    weather = "Unknown"
    for key, canon in [
        ("heavysnow", "Heavysnow"),
        ("lightsnow", "Lightsnow"),
        ("sleet", "Sleet"),
        ("rain", "Rain"),
        ("fog", "Fog"),
        ("overcast", "Overcast"),
        ("normal", "Normal"),
    ]:
        if key in raw_w:
            weather = canon
            break
    return {"road_type": road, "capture_time": tod, "weather": weather}


def parse_v2_label(path: Path) -> tuple[dict[str, str], list[dict]]:
    lines = [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return {}, []
    header = lines[0]
    try:
        temp_idx, tstamp = header.split(", ")
    except ValueError:
        # Official K-Radar v2.0 line-break edge case
        _, header_prime, line0 = header.split("*", 2)
        header = "*" + header_prime
        temp_idx, tstamp = header.split(", ")
        lines.insert(1, "*" + line0)
        lines[0] = header
    parts = temp_idx.split("=")[1].split("_")
    idx_map = {
        "rdr": parts[0],
        "ldr64": parts[1],
        "camf": parts[2],
        "ldr128": parts[3],
        "camr": parts[4],
        "tstamp": tstamp.split("=")[1],
    }
    objs = []
    for ln in lines[1:]:
        vals = [v.strip() for v in ln.split(",")]
        if len(vals) < 10 or vals[0] != "*":
            continue
        cls_name = vals[2]
        x, y, z = float(vals[3]), float(vals[4]), float(vals[5])
        th = math.radians(float(vals[6]))
        l, w, h = 2.0 * float(vals[7]), 2.0 * float(vals[8]), 2.0 * float(vals[9])
        objs.append({"cls": cls_name, "x": x, "y": y, "z": z, "th": th, "l": l, "w": w, "h": h})
    return idx_map, objs


def load_radar_lidar_calib(seq_dir: Path) -> tuple[float, float, float]:
    calib_file = seq_dir / "info_calib" / "calib_radar_lidar.txt"
    lines = [ln.strip() for ln in calib_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    vals = [float(v.strip()) for v in lines[1].split(",")]
    return vals[1], vals[2], Z_OFFSET_LIDAR_TO_RADAR


def find_radar_pc_file(seq_dir: Path, rdr_idx: str) -> Path | None:
    candidates = [
        seq_dir / "radar_pc" / f"rdr_sparse_doppler_{rdr_idx}.npy",
        seq_dir / "radar_pc" / f"rpc_{rdr_idx}.npy",
        seq_dir / "radar_pc_polar1p" / f"rpc_{rdr_idx}.npy",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def build_sequence_disjoint_split(seq_meta: dict[str, dict], seed: int = 20261215) -> dict:
    """Create strict sequence-disjoint 7-weather stratified split (0 sequence overlap)."""
    rng = random.Random(seed)
    by_weather: dict[str, list[str]] = defaultdict(list)
    for seq_id, info in sorted(seq_meta.items(), key=lambda kv: int(kv[0])):
        by_weather[info["weather"]].append(seq_id)

    train_fit: list[str] = []
    cal_holdout: list[str] = []
    test_disjoint: list[str] = []

    for w in WEATHER_ORDER:
        seqs = list(by_weather.get(w, []))
        rng.shuffle(seqs)
        n = len(seqs)
        if n == 0:
            continue
        if n == 2:
            # 1 train_fit, 1 test_disjoint (cal borrows via 5-fold cross-conformal)
            train_fit.append(seqs[0])
            test_disjoint.append(seqs[1])
        else:
            n_test = max(1, round(n * 0.25))
            n_cal = max(1, round((n - n_test) * 0.20))
            test_disjoint.extend(seqs[:n_test])
            cal_holdout.extend(seqs[n_test : n_test + n_cal])
            train_fit.extend(seqs[n_test + n_cal :])

    # Also build 5-fold sequence-disjoint CV across all 58 sequences
    all_seqs = sorted(seq_meta.keys(), key=int)
    rng2 = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(5)]
    for w in WEATHER_ORDER:
        seqs = list(by_weather.get(w, []))
        rng2.shuffle(seqs)
        for i, s in enumerate(seqs):
            folds[i % 5].append(s)

    s_train, s_cal, s_test = set(train_fit), set(cal_holdout), set(test_disjoint)
    assert len(s_train & s_cal) == 0
    assert len(s_train & s_test) == 0
    assert len(s_cal & s_test) == 0
    assert len(s_train | s_cal | s_test) == len(all_seqs)

    return {
        "seed": seed,
        "protocol": "strict_sequence_disjoint_7weather_stratified",
        "train_fit_seqs": sorted(train_fit, key=int),
        "cal_holdout_seqs": sorted(cal_holdout, key=int),
        "test_disjoint_seqs": sorted(test_disjoint, key=int),
        "overlap_counts": {
            "train_cal": len(s_train & s_cal),
            "train_test": len(s_train & s_test),
            "cal_test": len(s_cal & s_test),
        },
        "five_fold_seq_cv": [sorted(f, key=int) for f in folds],
    }


def box3d_corners_radar(obj: dict, dx: float, dy: float, dz: float) -> np.ndarray:
    cx, cy, cz = obj["x"] + dx, obj["y"] + dy, obj["z"] + dz
    l, w, h, th = obj["l"], obj["w"], obj["h"], obj["th"]
    xs = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2])
    ys = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2])
    zs = np.array([-h / 2, -h / 2, -h / 2, -h / 2, h / 2, h / 2, h / 2, h / 2])
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    corners = (rot @ np.vstack([xs, ys, zs])).T + np.array([cx, cy, cz])
    return corners


def project_points(pts_radar: np.ndarray, rdr2img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hom = np.concatenate([pts_radar[:, :3], np.ones((len(pts_radar), 1), dtype=np.float64)], axis=1)
    proj = (rdr2img @ hom.T).T
    depth = proj[:, 2]
    uv = proj[:, :2] / np.maximum(depth[:, None], 1e-6)
    return uv, depth


def render_gate0_projection_grid(
    root: Path,
    seq_meta: dict[str, dict],
    lbl_root: Path,
    vis_out: Path,
    seed: int = 20261215,
) -> str:
    vis_out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Pick 12 representative sequences covering all 7 real weather conditions
    by_weather: dict[str, list[str]] = defaultdict(list)
    for seq_id, info in seq_meta.items():
        by_weather[info["weather"]].append(seq_id)

    chosen_seqs: list[str] = []
    # First guarantee at least 1 per weather
    for w in WEATHER_ORDER:
        seqs = sorted(by_weather.get(w, []), key=int)
        if seqs:
            chosen_seqs.append(rng.choice(seqs))
    # Fill up to 12 prioritizing adverse weather (Rain, Fog, Sleet, Lightsnow, Heavysnow)
    priority = ["Heavysnow", "Rain", "Fog", "Sleet", "Lightsnow", "Normal", "Overcast"]
    for w in priority:
        if len(chosen_seqs) >= 12:
            break
        cands = [s for s in sorted(by_weather.get(w, []), key=int) if s not in chosen_seqs]
        if cands:
            chosen_seqs.append(rng.choice(cands))

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(18, 13), dpi=130)
    axes_flat = axes.ravel()
    drawn = 0

    for ax, seq_id in zip(axes_flat, chosen_seqs[:12]):
        seq_dir = root / "sequences" / seq_id
        seq_lbl_dir = lbl_root / seq_id
        lbl_files = sorted(seq_lbl_dir.glob("*.txt"))
        dx, dy, dz = load_radar_lidar_calib(seq_dir)
        t_params = pickle.load((root / "resources" / "cam_calib" / "T_params_seq" / seq_id).open("rb"))["front0"]
        rdr2img = np.asarray(t_params["radar2image"], dtype=np.float64)

        # Pick a frame with at least 1 Sedan or Bus/Truck in front FOV
        chosen_sample = None
        sample_pool = rng.sample(lbl_files, min(len(lbl_files), 60))
        for lf in sample_pool:
            idx_map, objs = parse_v2_label(lf)
            target_objs = [
                o for o in objs
                if o["cls"] in ("Sedan", "Bus or Truck")
                and 4.0 <= (o["x"] + dx) <= 55.0
                and abs(o["y"] + dy) <= 14.0
            ]
            img_p = seq_dir / "cam-front" / f"{idx_map['camf']}.png"
            pc_p = find_radar_pc_file(seq_dir, idx_map["rdr"])
            if target_objs and img_p.exists() and pc_p is not None:
                chosen_sample = (lf.name, idx_map, target_objs, img_p, pc_p)
                break
        if chosen_sample is None and lbl_files:
            lf = lbl_files[len(lbl_files) // 2]
            idx_map, objs = parse_v2_label(lf)
            chosen_sample = (lf.name, idx_map, objs, seq_dir / "cam-front" / f"{idx_map['camf']}.png", find_radar_pc_file(seq_dir, idx_map["rdr"]))

        if chosen_sample is None:
            ax.axis("off")
            continue

        lbl_name, idx_map, objs, img_p, pc_p = chosen_sample
        img_bgr = cv2.imread(str(img_p))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = img_rgb.shape[:2]

        pc = np.load(pc_p)
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
        roi_m = (x >= 2.0) & (x <= 72.0) & (y >= -16.0) & (y <= 16.0) & (z >= -2.0) & (z <= 6.0)
        pc_roi = pc[roi_m]
        uv_pc, d_pc = project_points(pc_roi, rdr2img)
        vis_m = (d_pc > 2.0) & (uv_pc[:, 0] >= 0) & (uv_pc[:, 0] < w_img) & (uv_pc[:, 1] >= 0) & (uv_pc[:, 1] < h_img)

        ax.imshow(img_rgb)
        if np.any(vis_m):
            # Plot highest-power half of radar points for visual clarity
            pw = pc_roi[vis_m, 3]
            hi = pw >= np.percentile(pw, 75)
            ax.scatter(
                uv_pc[vis_m][hi, 0],
                uv_pc[vis_m][hi, 1],
                c=d_pc[vis_m][hi],
                cmap="turbo",
                s=2.5,
                alpha=0.55,
                vmin=5.0,
                vmax=65.0,
                linewidths=0,
            )

        for obj in objs:
            corners = box3d_corners_radar(obj, dx, dy, dz)
            uv_c, d_c = project_points(corners, rdr2img)
            if np.any(d_c <= 1.0):
                continue
            color = "#00FF66" if obj["cls"] == "Sedan" else "#FF9900"
            for i0, i1 in edges:
                ax.plot([uv_c[i0, 0], uv_c[i1, 0]], [uv_c[i0, 1], uv_c[i1, 1]], color=color, linewidth=1.6)

        ax.set_xlim(0, w_img)
        ax.set_ylim(h_img, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        info = seq_meta[seq_id]
        ax.set_title(
            f"Seq {seq_id} | {info['weather']} ({info['capture_time']}, {info['road_type']}) | "
            f"frame={idx_map['camf']} | {len(objs)} GT",
            fontsize=9,
            fontweight="bold",
        )
        drawn += 1

    fig.suptitle(
        "ConfRad4D Calibration Check: 3D GT Boxes (Green=Sedan, Orange=Bus/Truck) + Top-25% 4D Radar PC on cam-front",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_png = vis_out / "gate0_projection_grid.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return str(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic Phase 0 audit of K-Radar slim dataset (0-GPU).")
    parser.add_argument("--root", type=Path, required=True, help="Path to data/kradar_slim")
    parser.add_argument("--out", type=Path, default=Path("experiments/phase0_kradar_audit.json"))
    parser.add_argument("--vis-out", type=Path, default=Path("experiments/phase0_vis_check"))
    parser.add_argument("--sample-tensors", type=int, default=200, help="Frames sampled for tensor NaN/Inf/shape check")
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"[ERROR] K-Radar slim directory not found: {args.root}")

    train_entries = parse_split_entries(args.root / "resources" / "split" / "train.txt")
    test_entries = parse_split_entries(args.root / "resources" / "split" / "test.txt")
    train_set = set(train_entries)
    test_set = set(test_entries)
    frame_overlap = sorted(train_set & test_set)
    train_seqs = {s for s, _ in train_entries}
    test_seqs = {s for s, _ in test_entries}

    seq_root = args.root / "sequences"
    lbl_v2_root = args.root / "kradar_revised_label_v2_0" / "KRadar_refined_label_by_UWIPL"
    lbl_v21_root = args.root / "kradar_revised_label_v2_1" / "KRadar_revised_visibility"
    t_params_root = args.root / "resources" / "cam_calib" / "T_params_seq"

    found_bloat: list[str] = []
    weather_seq_counts: Counter[str] = Counter()
    weather_frame_counts: dict[str, Counter[str]] = {"train": Counter(), "test": Counter()}
    seq_meta: dict[str, dict] = {}

    for seq_dir in sorted(seq_root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
        if not seq_dir.is_dir() or not seq_dir.name.isdigit():
            continue
        sub_names = {p.name for p in seq_dir.iterdir() if p.is_dir()}
        bloat_hits = sub_names & FORBIDDEN_BLOAT_DIRS
        if bloat_hits:
            found_bloat.append(f"{seq_dir.name}:{sorted(bloat_hits)}")

        desc = parse_description(seq_dir / "description.txt")
        weather_seq_counts[desc["weather"]] += 1

        cam_dir = seq_dir / "cam-front"
        pc_dir = seq_dir / "radar_pc" if (seq_dir / "radar_pc").exists() else (seq_dir / "radar_pc_polar1p")
        seq_meta[seq_dir.name] = {
            **desc,
            "cam_front_files": len(list(cam_dir.glob("*.png"))) if cam_dir.exists() else 0,
            "radar_pc_files": len(list(pc_dir.glob("*.npy"))) if pc_dir.exists() else 0,
            "has_info_calib": (seq_dir / "info_calib" / "calib_radar_lidar.txt").exists(),
            "has_t_params": (t_params_root / seq_dir.name).exists(),
            "has_v2_labels": (lbl_v2_root / seq_dir.name).exists(),
        }

    # Verify every single frame in official train.txt + test.txt
    missing_lbl, missing_cam, missing_pc = 0, 0, 0
    class_counts = {"train": Counter(), "test": Counter()}
    valid_samples: list[tuple[str, str, Path, Path]] = []

    for split_name, entries in [("train", train_entries), ("test", test_entries)]:
        for seq_id, lbl_name in entries:
            w = seq_meta.get(seq_id, {}).get("weather", "Unknown")
            weather_frame_counts[split_name][w] += 1
            lf = lbl_v2_root / seq_id / lbl_name
            if not lf.exists():
                missing_lbl += 1
                continue
            idx_map, objs = parse_v2_label(lf)
            for o in objs:
                if o["cls"] in ("Sedan", "Bus or Truck"):
                    class_counts[split_name][o["cls"]] += 1
            seq_dir = seq_root / seq_id
            cam_p = seq_dir / "cam-front" / f"{idx_map['camf']}.png"
            pc_p = find_radar_pc_file(seq_dir, idx_map["rdr"])
            if not cam_p.exists():
                missing_cam += 1
            if pc_p is None:
                missing_pc += 1
            if cam_p.exists() and pc_p is not None:
                valid_samples.append((seq_id, lbl_name, cam_p, pc_p))

    # Sample tensor hygiene check (radar + image)
    rng = random.Random(20261215)
    sample_check = rng.sample(valid_samples, min(args.sample_tensors, len(valid_samples)))
    nan_inf_hits = 0
    bad_shape_hits = 0
    roi_pts_list = []
    dop_abs_p95 = []
    img_shapes: Counter[str] = Counter()
    pc_dtypes: Counter[str] = Counter()

    x0, x1, y0, y1, z0, z1 = OFFICIAL_ROI
    for seq_id, lbl_name, cam_p, pc_p in sample_check:
        arr = np.load(pc_p)
        pc_dtypes[str(arr.dtype)] += 1
        if arr.ndim != 2 or arr.shape[1] < 5:
            bad_shape_hits += 1
        if not np.all(np.isfinite(arr)):
            nan_inf_hits += 1
        m = (
            (arr[:, 0] >= x0) & (arr[:, 0] <= x1)
            & (arr[:, 1] >= y0) & (arr[:, 1] <= y1)
            & (arr[:, 2] >= z0) & (arr[:, 2] <= z1)
        )
        roi_pts_list.append(int(m.sum()))
        if m.sum() > 0:
            dop_abs_p95.append(float(np.percentile(np.abs(arr[m, 4]), 95)))
        img = cv2.imread(str(cam_p))
        if img is None:
            bad_shape_hits += 1
        else:
            img_shapes[f"{img.shape[1]}x{img.shape[0]}x{img.shape[2]}"] += 1

    # Build & save strict sequence-disjoint conformal split
    disjoint_split = build_sequence_disjoint_split(seq_meta, seed=20261215)
    disjoint_path = args.root / "resources" / "split" / "seq_disjoint_conformal.json"
    disjoint_path.write_text(json.dumps(disjoint_split, indent=2), encoding="utf-8")

    # Render Gate 0 projection contact sheet
    vis_grid_path = render_gate0_projection_grid(args.root, seq_meta, lbl_v2_root, args.vis_out)

    gate0_pass = (
        len(found_bloat) == 0
        and len(seq_meta) == 58
        and len(frame_overlap) == 0
        and missing_lbl == 0
        and missing_cam == 0
        and missing_pc == 0
        and nan_inf_hits == 0
        and bad_shape_hits == 0
        and disjoint_split["overlap_counts"]["train_cal"] == 0
        and disjoint_split["overlap_counts"]["train_test"] == 0
        and disjoint_split["overlap_counts"]["cal_test"] == 0
    )

    report = {
        "dataset": "K-Radar Slim (Polar Top-1% 4D Radar + Doppler + Undistorted cam-front + v2.0/v2.1 Labels)",
        "root": str(args.root.resolve()),
        "detected_sequences": len(seq_meta),
        "forbidden_bloat_detected": found_bloat,
        "official_split_audit": {
            "train_frames": len(train_entries),
            "test_frames": len(test_entries),
            "total_frames": len(train_entries) + len(test_entries),
            "frame_overlap_count": len(frame_overlap),
            "train_seq_count": len(train_seqs),
            "test_seq_count": len(test_seqs),
            "note": "Official K-Radar splits within all 58 sequences (0 frame overlap, 58 shared seqs); use seq_disjoint_conformal.json for strict sequence-disjoint C-SEB conformal calibration.",
        },
        "strict_sequence_disjoint_split": {
            "saved_to": str(disjoint_path),
            "train_fit_seqs": len(disjoint_split["train_fit_seqs"]),
            "cal_holdout_seqs": len(disjoint_split["cal_holdout_seqs"]),
            "test_disjoint_seqs": len(disjoint_split["test_disjoint_seqs"]),
            "overlap_counts": disjoint_split["overlap_counts"],
        },
        "file_completeness": {
            "missing_v2_labels": missing_lbl,
            "missing_cam_front": missing_cam,
            "missing_radar_pc": missing_pc,
            "has_v2_1_labels": lbl_v21_root.exists(),
            "all_58_have_calib": all(v["has_info_calib"] for v in seq_meta.values()),
            "all_58_have_t_params": all(v["has_t_params"] for v in seq_meta.values()),
        },
        "tensor_hygiene_sample": {
            "sampled_frames": len(sample_check),
            "nan_inf_hits": nan_inf_hits,
            "bad_shape_hits": bad_shape_hits,
            "pc_dtypes": dict(pc_dtypes),
            "img_shapes": dict(img_shapes),
            "roi_pts_mean": round(float(np.mean(roi_pts_list)), 1) if roi_pts_list else 0.0,
            "roi_pts_min": int(np.min(roi_pts_list)) if roi_pts_list else 0,
            "roi_pts_max": int(np.max(roi_pts_list)) if roi_pts_list else 0,
            "doppler_abs_p95_mean_mps": round(float(np.mean(dop_abs_p95)), 3) if dop_abs_p95 else 0.0,
        },
        "weather_sequence_distribution": {w: weather_seq_counts.get(w, 0) for w in WEATHER_ORDER},
        "weather_frame_distribution": {
            "train": {w: weather_frame_counts["train"].get(w, 0) for w in WEATHER_ORDER},
            "test": {w: weather_frame_counts["test"].get(w, 0) for w in WEATHER_ORDER},
        },
        "v2_object_counts": {
            "train": dict(class_counts["train"]),
            "test": dict(class_counts["test"]),
        },
        "gate0_vis_contact_sheet": vis_grid_path,
        "gate0_pass": gate0_pass,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not gate0_pass:
        raise SystemExit("[GATE 0 FAILED] Please inspect audit report above before training.")


if __name__ == "__main__":
    main()
