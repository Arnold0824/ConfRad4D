"""K-Radar Slim Dataset (4D Radar Point Cloud w/ Doppler + Undistorted Front Camera + v2.0 Labels).

Supports:
- Official K-Radar split ('train', 'test') for apples-to-apples comparison with RTNH / DPFT / ASF.
- Strict sequence-disjoint split ('seq_train', 'seq_cal', 'seq_test', or 'cv_train_k'/'cv_val_k')
  from resources/split/seq_disjoint_conformal.json for zero-leakage GUM C-SEB calibration.
- Low-data efficiency subsampling by sequence (data_fraction in (0, 1]).
- Fast pre-parsed metadata index cache (<0.2s startup for all 34,994 frames).
- Exact radar2image updates under resize/crop, synchronized BEV/image horizontal flip,
  training extrinsic jitter (±1.5 deg), camera degradation augmentation,
  and deterministic inference stress tests (extrinsic drift ±0..3 deg, camera occlusion 0..100%).
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as ScipyRot
from torch.utils.data import Dataset

from src.datasets.pillarize import pillarize_radar_points, project_gt_boxes_to_2d_fg_mask, project_radar_sparse_depth


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
Z_OFFSET_LIDAR_TO_RADAR = 0.7

WEATHER_LIST = ["Normal", "Overcast", "Fog", "Rain", "Sleet", "Lightsnow", "Heavysnow"]
CLASS_TO_ID_KRADAR = {"Sedan": 0, "Bus or Truck": 1}


def _canonical_weather(text: str) -> str:
    raw = text.lower().replace(" ", "").replace("_", "")
    for key, canon in [
        ("heavysnow", "Heavysnow"),
        ("lightsnow", "Lightsnow"),
        ("sleet", "Sleet"),
        ("rain", "Rain"),
        ("fog", "Fog"),
        ("overcast", "Overcast"),
        ("normal", "Normal"),
    ]:
        if key in raw:
            return canon
    return "Unknown"


def _parse_v2_label_file(path: Path) -> tuple[dict[str, str], list[tuple[int, float, float, float, float, float, float, float]]]:
    lines = [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return {}, []
    header = lines[0]
    try:
        temp_idx, tstamp = header.split(", ")
    except ValueError:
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
        if cls_name not in CLASS_TO_ID_KRADAR:
            continue
        cid = CLASS_TO_ID_KRADAR[cls_name]
        x, y, z = float(vals[3]), float(vals[4]), float(vals[5])
        th = math.radians(float(vals[6]))
        l, w, h = 2.0 * float(vals[7]), 2.0 * float(vals[8]), 2.0 * float(vals[9])
        objs.append((cid, x, y, z, l, w, h, th))
    return idx_map, objs


def build_kradar_index(root: str | Path, out_path: str | Path | None = None) -> dict[str, Any]:
    """Pre-parse all 34,994 K-Radar v2.0 labels, sequence metadata, and calibrations into one fast cache."""
    root = Path(root)
    seq_root = root / "sequences"
    lbl_root = root / "kradar_revised_label_v2_0" / "KRadar_refined_label_by_UWIPL"
    t_params_root = root / "resources" / "cam_calib" / "T_params_seq"

    seq_info: dict[str, dict[str, Any]] = {}
    for seq_dir in sorted(seq_root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
        if not seq_dir.is_dir() or not seq_dir.name.isdigit():
            continue
        sid = seq_dir.name
        desc_txt = (seq_dir / "description.txt").read_text(encoding="utf-8", errors="ignore").strip()
        dparts = [p.strip() for p in desc_txt.split(",")]
        road_type = dparts[0] if len(dparts) > 0 else "unknown"
        capture_time = dparts[1] if len(dparts) > 1 else "unknown"
        weather = _canonical_weather(desc_txt)

        calib_lines = [
            ln.strip()
            for ln in (seq_dir / "info_calib" / "calib_radar_lidar.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cvals = [float(v.strip()) for v in calib_lines[1].split(",")]
        dx, dy, dz = cvals[1], cvals[2], Z_OFFSET_LIDAR_TO_RADAR

        t_front0 = pickle.load((t_params_root / sid).open("rb"))["front0"]
        pc_subdir = "radar_pc" if (seq_dir / "radar_pc").exists() else "radar_pc_polar1p"
        seq_info[sid] = {
            "weather": weather,
            "road_type": road_type,
            "capture_time": capture_time,
            "calib_xyz": (dx, dy, dz),
            "radar2image": np.asarray(t_front0["radar2image"], dtype=np.float32),
            "radar2camera": np.asarray(t_front0["radar2camera"], dtype=np.float32),
            "camera_intrinsics": np.asarray(t_front0["camera_intrinsics"], dtype=np.float32),
            "pc_subdir": pc_subdir,
        }

    records: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "test"):
        split_file = root / "resources" / "split" / f"{split_name}.txt"
        recs = []
        for line in split_file.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if not tok or "," not in tok:
                continue
            sid, lbl_name = [x.strip() for x in tok.split(",", 1)]
            lf = lbl_root / sid / lbl_name
            idx_map, raw_objs = _parse_v2_label_file(lf)
            dx, dy, dz = seq_info[sid]["calib_xyz"]
            # Convert LiDAR-frame GT boxes into Radar frame immediately!
            boxes_radar = []
            cls_ids = []
            for cid, x, y, z, l, w, h, th in raw_objs:
                boxes_radar.append([x + dx, y + dy, z + dz, l, w, h, th])
                cls_ids.append(cid)
            boxes_np = np.asarray(boxes_radar, dtype=np.float32).reshape(-1, 7)
            cls_np = np.asarray(cls_ids, dtype=np.int64)
            pc_sub = seq_info[sid]["pc_subdir"]
            pc_prefix = "rdr_sparse_doppler_" if pc_sub == "radar_pc" else "rpc_"
            recs.append(
                {
                    "seq": sid,
                    "lbl_name": lbl_name,
                    "rdr_idx": idx_map["rdr"],
                    "camf_idx": idx_map["camf"],
                    "pc_rel": f"sequences/{sid}/{pc_sub}/{pc_prefix}{idx_map['rdr']}.npy",
                    "img_rel": f"sequences/{sid}/cam-front/{idx_map['camf']}.png",
                    "boxes": boxes_np,
                    "labels": cls_np,
                }
            )
        records[split_name] = recs

    index = {"version": "kradar_slim_v1", "seq_info": seq_info, "splits": records}
    if out_path is None:
        out_path = root / "kradar_slim_index.pkl"
    out_path = Path(out_path)
    tmp = out_path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)
    return index


def compute_resize_crop_matrix(
    orig_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int, int, int]]:
    """Compute exact 4x4 homogeneous pixel transform matrix M_pix for aspect-preserving resize + bottom-aligned crop.

    M_pix multiplies homogeneous [u*d, v*d, d, 1]^T BEFORE dividing by d, so translations live in column 2.
    """
    h_orig, w_orig = orig_hw
    h_out, w_out = target_hw
    scale = max(w_out / float(w_orig), h_out / float(h_orig))
    w_res = int(round(w_orig * scale))
    h_res = int(round(h_orig * scale))
    sx = w_res / float(w_orig)
    sy = h_res / float(h_orig)
    # Bottom-aligned vertical crop (removes top sky, preserves road & horizon); center horizontal crop
    cx = max(0, (w_res - w_out) // 2)
    cy = max(0, h_res - h_out)
    m_pix = np.array(
        [
            [sx, 0.0, -float(cx), 0.0],
            [0.0, sy, -float(cy), 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return m_pix, (w_res, h_res), (cx, cy, cx + w_out, cy + h_out)


def apply_extrinsic_rotation(radar2image: np.ndarray, yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Apply small 3D rotational misalignment (in radar frame) to radar2image."""
    if abs(yaw_deg) < 1e-6 and abs(pitch_deg) < 1e-6 and abs(roll_deg) < 1e-6:
        return radar2image
    r_mat = ScipyRot.from_euler("zyx", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix().astype(np.float32)
    t_rot = np.eye(4, dtype=np.float32)
    t_rot[:3, :3] = r_mat
    return (radar2image @ t_rot).astype(np.float32)


def apply_camera_degradation(
    img_rgb_u8: np.ndarray,
    rng: np.random.Generator,
    mode: str = "random",
    severity: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Apply realistic camera degradation (noise, blur, low-light, partial/full blackout).

    Returns (degraded_rgb_u8, is_heavy_dropout_flag in [0, 1]).
    """
    h, w = img_rgb_u8.shape[:2]
    img = img_rgb_u8.astype(np.float32)

    if mode == "random":
        choice = rng.choice(["noise", "blur", "lowlight", "occlusion", "blackout"], p=[0.25, 0.25, 0.20, 0.20, 0.10])
    else:
        choice = mode

    if choice == "blackout" or (choice == "occlusion" and severity >= 0.999):
        return np.zeros_like(img_rgb_u8), 1.0

    if choice == "noise":
        sigma = float(rng.uniform(15.0, 50.0) if mode == "random" else 55.0 * severity)
        noisy = np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 255.0)
        return noisy.astype(np.uint8), min(1.0, sigma / 60.0)

    if choice == "blur":
        k = int(rng.choice([7, 11, 15]) if mode == "random" else max(3, int(round(3 + 18 * severity)) | 1))
        blurred = cv2.GaussianBlur(img_rgb_u8, (k, k), 0)
        return blurred, min(1.0, k / 21.0)

    if choice == "lowlight":
        gamma = float(rng.uniform(2.0, 4.0) if mode == "random" else 1.0 + 3.5 * severity)
        gain = float(rng.uniform(0.20, 0.55) if mode == "random" else max(0.10, 1.0 - 0.85 * severity))
        dark = np.clip(((img / 255.0) ** gamma) * 255.0 * gain, 0.0, 255.0)
        return dark.astype(np.uint8), min(1.0, 1.0 - gain)

    if choice == "occlusion":
        frac = float(rng.uniform(0.25, 0.75) if mode == "random" else np.clip(severity, 0.0, 1.0))
        out = img_rgb_u8.copy()
        occ_h = int(round(h * math.sqrt(frac)))
        occ_w = int(round(w * math.sqrt(frac)))
        y0 = int(rng.integers(0, max(1, h - occ_h + 1)))
        x0 = int(rng.integers(0, max(1, w - occ_w + 1)))
        out[y0 : y0 + occ_h, x0 : x0 + occ_w] = 0
        return out, frac

    return img_rgb_u8, 0.0


class KRadarSlimDataset(Dataset):
    """Production K-Radar Slim PyTorch Dataset (0-LiDAR, 4D Radar + Front Camera)."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        pc_range: list[float] | tuple[float, ...] = (0.0, -16.0, -2.0, 72.0, 16.0, 7.6),
        voxel_size: list[float] | tuple[float, ...] = (0.40, 0.40, 9.6),
        max_pillars: int = 12000,
        max_points_per_pillar: int = 32,
        image_size: tuple[int, int] = (384, 768),
        augment: bool = False,
        extrinsic_jitter_deg: float = 1.5,
        camera_degradation_prob: float = 0.25,
        data_fraction: float = 1.0,
        seed: int = 20261215,
        stress_extrinsic_deg: tuple[float, float, float] | None = None,
        stress_camera_mode: str | None = None,
        stress_camera_severity: float = 0.0,
        max_samples: int | None = None,
        depth_stride: int = 8,
        aux_2d_fg: bool = False,
        roll_jitter_ratio: float = 0.5,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.pc_range = tuple(float(v) for v in pc_range)
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.max_pillars = int(max_pillars)
        self.max_points_per_pillar = int(max_points_per_pillar)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.augment = bool(augment)
        self.extrinsic_jitter_deg = float(extrinsic_jitter_deg)
        self.camera_degradation_prob = float(camera_degradation_prob)
        self.stress_extrinsic_deg = stress_extrinsic_deg
        self.stress_camera_mode = stress_camera_mode
        self.stress_camera_severity = float(stress_camera_severity)
        self.base_seed = int(seed)
        self.depth_stride = int(depth_stride)
        self.aux_2d_fg = bool(aux_2d_fg)
        self.roll_jitter_ratio = float(roll_jitter_ratio)

        idx_path = self.root / "kradar_slim_index.pkl"
        if not idx_path.exists():
            index = build_kradar_index(self.root, idx_path)
        else:
            with idx_path.open("rb") as f:
                index = pickle.load(f)

        self.seq_info = index["seq_info"]
        self.records = self._select_records(index, split, data_fraction, seed)
        if max_samples is not None and max_samples > 0:
            self.records = self.records[: int(max_samples)]

        self.m_pix, self.resize_wh, self.crop_xyxy = compute_resize_crop_matrix((720, 1280), self.image_size)
        self.grid_x = int(round((self.pc_range[3] - self.pc_range[0]) / self.voxel_size[0]))
        self.grid_y = int(round((self.pc_range[4] - self.pc_range[1]) / self.voxel_size[1]))

    def _select_records(
        self,
        index: dict[str, Any],
        split: str,
        data_fraction: float,
        seed: int,
    ) -> list[dict[str, Any]]:
        if split in ("train", "test"):
            recs = list(index["splits"][split])
        elif split in ("seq_train", "seq_cal", "seq_test") or split.startswith("cv_"):
            dj_path = self.root / "resources" / "split" / "seq_disjoint_conformal.json"
            dj = json.loads(dj_path.read_text(encoding="utf-8"))
            all_recs = index["splits"]["train"] + index["splits"]["test"]
            if split == "seq_train":
                allowed = set(dj["train_fit_seqs"])
            elif split == "seq_cal":
                allowed = set(dj["cal_holdout_seqs"])
            elif split == "seq_test":
                allowed = set(dj["test_disjoint_seqs"])
            elif split.startswith("cv_val_"):
                fold_k = int(split.split("_")[-1])
                allowed = set(dj["five_fold_seq_cv"][fold_k])
            elif split.startswith("cv_train_"):
                fold_k = int(split.split("_")[-1])
                val_set = set(dj["five_fold_seq_cv"][fold_k])
                allowed = {s for f in dj["five_fold_seq_cv"] for s in f if s not in val_set}
            else:
                raise ValueError(f"Unsupported split: {split}")
            recs = [r for r in all_recs if r["seq"] in allowed]
        else:
            raise ValueError(f"Unsupported split: {split}")

        if 0.0 < data_fraction < 1.0:
            # Stratified subsampling by sequence to avoid frame leakage
            rng = np.random.default_rng(seed)
            by_seq: dict[str, list[dict[str, Any]]] = {}
            for r in recs:
                by_seq.setdefault(r["seq"], []).append(r)
            out = []
            for seq_id in sorted(by_seq.keys(), key=int):
                srecs = by_seq[seq_id]
                k = max(1, int(round(len(srecs) * data_fraction)))
                sel_idx = sorted(rng.choice(len(srecs), size=k, replace=False).tolist())
                out.extend(srecs[i] for i in sel_idx)
            recs = out
        return recs

    def __len__(self) -> int:
        return len(self.records)

    def _filter_boxes_roi(self, boxes: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if boxes.shape[0] == 0:
            return boxes, labels
        x0, y0, z0, x1, y1, z1 = self.pc_range
        m = (
            (boxes[:, 0] >= x0) & (boxes[:, 0] <= x1)
            & (boxes[:, 1] >= y0) & (boxes[:, 1] <= y1)
            & (boxes[:, 2] >= z0) & (boxes[:, 2] <= z1)
        )
        return boxes[m], labels[m]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        seq = rec["seq"]
        sinfo = self.seq_info[seq]

        # 1. Load 4D radar point cloud [N, 5] float32: [x, y, z, power, doppler]
        points = np.load(self.root / rec["pc_rel"]).astype(np.float32, copy=True)
        if points.shape[1] > 5:
            points = points[:, :5]

        # 2. Load undistorted front camera RGB (1280x720) -> resize & bottom-aligned crop -> [H_out, W_out, 3]
        img_bgr = cv2.imread(str(self.root / rec["img_rel"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read camera image: {self.root / rec['img_rel']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_res = cv2.resize(img_rgb, self.resize_wh, interpolation=cv2.INTER_LINEAR)
        x0c, y0c, x1c, y1c = self.crop_xyxy
        img_crop = img_res[y0c:y1c, x0c:x1c].copy()

        # Updated radar2image for the resized/cropped image
        r2i_clean = (self.m_pix @ sinfo["radar2image"]).astype(np.float32)

        # GT boxes in Radar frame [M, 7]: [x, y, z, l, w, h, th]
        boxes = rec["boxes"].copy()
        labels = rec["labels"].copy()

        # RNG: stochastic in train, deterministic per-frame in eval/stress
        if self.augment:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.base_seed + idx)

        cam_degraded_flag = 0.0

        # 3. Synchronized Training Augmentations (BEV + Image + Projection Matrix)
        if self.augment:
            # 3a. Random synchronized horizontal flip (BEV y -> -y, th -> -th, image left-right flip)
            if rng.random() < 0.5:
                points[:, 1] = -points[:, 1]
                if boxes.shape[0] > 0:
                    boxes[:, 1] = -boxes[:, 1]
                    boxes[:, 6] = -boxes[:, 6]
                img_crop = np.ascontiguousarray(img_crop[:, ::-1, :])
                w_out = self.image_size[1]
                m_flip = np.array(
                    [
                        [-1.0, 0.0, float(w_out - 1), 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                s_yflip = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
                r2i_clean = (m_flip @ r2i_clean @ s_yflip).astype(np.float32)

            # 3a-2. Exact projection-invariant global BEV rotation (±8°) & scale (0.95..1.05)
            # Breaks sequence memorization while keeping r2i_new @ p_new == r2i @ p (0.0000 px error!)
            if rng.random() < 0.75:
                rot_rad = math.radians(float(rng.uniform(-8.0, 8.0)))
                sc = float(rng.uniform(0.95, 1.05))
                cr, sr = math.cos(rot_rad), math.sin(rot_rad)
                t_aug = np.array(
                    [
                        [sc * cr, -sc * sr, 0.0, 0.0],
                        [sc * sr, sc * cr, 0.0, 0.0],
                        [0.0, 0.0, sc, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                if points.shape[0] > 0:
                    px, py, pz = points[:, 0].copy(), points[:, 1].copy(), points[:, 2].copy()
                    points[:, 0] = sc * (cr * px - sr * py)
                    points[:, 1] = sc * (sr * px + cr * py)
                    points[:, 2] = sc * pz
                if boxes.shape[0] > 0:
                    bx, by, bz = boxes[:, 0].copy(), boxes[:, 1].copy(), boxes[:, 2].copy()
                    boxes[:, 0] = sc * (cr * bx - sr * by)
                    boxes[:, 1] = sc * (sr * bx + cr * by)
                    boxes[:, 2] = sc * bz
                    boxes[:, 3:6] = boxes[:, 3:6] * sc
                    boxes[:, 6] = boxes[:, 6] + rot_rad
                r2i_clean = (r2i_clean @ np.linalg.inv(t_aug).astype(np.float32)).astype(np.float32)

            # 3b. Subtle radar power/doppler noise jitter (physical sensor calibration tolerance)
            if rng.random() < 0.5 and points.shape[0] > 0:
                points[:, 3] = np.clip(points[:, 3] * rng.uniform(0.92, 1.08), 0.0, None)
                points[:, 4] = points[:, 4] + rng.normal(0.0, 0.02, size=points.shape[0]).astype(np.float32)

            # 3c. Extrinsic vibration jitter on projection fed to network
            r2i_input = r2i_clean
            ext_jitter_deg = np.zeros(3, dtype=np.float32)
            if self.extrinsic_jitter_deg > 0.0 and rng.random() < 0.7:
                lim = self.extrinsic_jitter_deg
                dyaw = float(rng.uniform(-lim, lim))
                dpitch = float(rng.uniform(-lim, lim))
                droll = float(rng.uniform(-self.roll_jitter_ratio * lim, self.roll_jitter_ratio * lim))
                ext_jitter_deg[:] = (dyaw, dpitch, droll)
                r2i_input = apply_extrinsic_rotation(r2i_clean, dyaw, dpitch, droll)

            # 3d. Camera degradation augmentation (forces RGC-Fusion reliability gate to learn fallback!)
            if self.camera_degradation_prob > 0.0 and rng.random() < self.camera_degradation_prob:
                img_crop, cam_degraded_flag = apply_camera_degradation(img_crop, rng, mode="random")
        else:
            r2i_input = r2i_clean
            ext_jitter_deg = np.zeros(3, dtype=np.float32)
            # Deterministic inference stress tests
            if self.stress_extrinsic_deg is not None:
                dyaw, dpitch, droll = self.stress_extrinsic_deg
                ext_jitter_deg[:] = (dyaw, dpitch, droll)
                r2i_input = apply_extrinsic_rotation(r2i_clean, dyaw, dpitch, droll)
            if self.stress_camera_mode is not None and self.stress_camera_severity > 0.0:
                img_crop, cam_degraded_flag = apply_camera_degradation(
                    img_crop, rng, mode=self.stress_camera_mode, severity=self.stress_camera_severity
                )

        # 4. Filter GT boxes to ROI
        boxes, labels = self._filter_boxes_roi(boxes, labels)

        # 5. Pillarize 4D radar points (Numba JIT, static shapes)
        pillar_pts, pillar_coords, pillar_num_pts, num_valid = pillarize_radar_points(
            points,
            pc_range=self.pc_range,
            voxel_size=self.voxel_size,
            max_pillars=self.max_pillars,
            max_points_per_pillar=self.max_points_per_pillar,
        )

        # 6. Radar sparse depth anchor map at 1/depth_stride image resolution (zero LiDAR!)
        d_stride = int(getattr(self, "depth_stride", 8))
        depth_map, depth_mask = project_radar_sparse_depth(
            points, r2i_clean, img_hw=self.image_size, stride=d_stride, d_min=2.0, d_max=self.pc_range[3]
        )

        # 7. Normalize image to float32 CHW (also provide [0,1] RGB for No-Ref Quality Head)
        img_01 = np.ascontiguousarray(img_crop.transpose(2, 0, 1), dtype=np.float32) / 255.0
        img_norm = (img_01 - IMAGENET_MEAN) / IMAGENET_STD

        item: dict[str, Any] = {
            "image": torch.from_numpy(img_norm),                 # [3, H, W] ImageNet-normalized
            "image_01": torch.from_numpy(img_01),                # [3, H, W] in [0, 1] for physical quality head
            "pillar_points": torch.from_numpy(pillar_pts),       # [P_max, N_p, 5]
            "pillar_coords": torch.from_numpy(pillar_coords),    # [P_max, 2] (gy, gx)
            "pillar_num_pts": torch.from_numpy(pillar_num_pts),  # [P_max]
            "num_valid_pillars": torch.tensor(num_valid, dtype=torch.int32),
            "radar2image": torch.from_numpy(r2i_input),          # [4, 4] (may have jitter/stress)
            "radar2image_clean": torch.from_numpy(r2i_clean),    # [4, 4] exact clean projection
            "ext_jitter_deg": torch.from_numpy(ext_jitter_deg),  # [3] (yaw, pitch, roll) deg for SO(3) calib loss
            "depth_map": torch.from_numpy(depth_map),            # [1, H/s, W/s]
            "depth_mask": torch.from_numpy(depth_mask),          # [1, H/s, W/s]
            "cam_degraded": torch.tensor(cam_degraded_flag, dtype=torch.float32),
            "gt_boxes": torch.from_numpy(boxes),                 # [M, 7] radar frame
            "gt_labels": torch.from_numpy(labels),               # [M] int64
            "meta": {
                "seq": seq,
                "lbl_name": rec["lbl_name"],
                "rdr_idx": rec["rdr_idx"],
                "camf_idx": rec["camf_idx"],
                "weather": sinfo["weather"],
                "capture_time": sinfo["capture_time"],
                "road_type": sinfo["road_type"],
            },
        }
        if getattr(self, "aux_2d_fg", False):
            fg_mask = project_gt_boxes_to_2d_fg_mask(
                boxes, labels, r2i_clean, self.image_size, stride=d_stride, num_classes=2
            )
            item["aux_fg_mask"] = torch.from_numpy(fg_mask)
        return item


def kradar_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fixed-shape tensors cleanly while keeping variable-length GT boxes as lists."""
    stack_keys = [
        "image",
        "image_01",
        "pillar_points",
        "pillar_coords",
        "pillar_num_pts",
        "num_valid_pillars",
        "radar2image",
        "radar2image_clean",
        "depth_map",
        "depth_mask",
        "cam_degraded",
    ]
    out: dict[str, Any] = {k: torch.stack([b[k] for b in batch], dim=0) for k in stack_keys}
    if "aux_fg_mask" in batch[0]:
        out["aux_fg_mask"] = torch.stack([b["aux_fg_mask"] for b in batch], dim=0)
    if "ext_jitter_deg" in batch[0]:
        out["ext_jitter_deg"] = torch.stack([b["ext_jitter_deg"] for b in batch], dim=0)
    out["gt_boxes"] = [b["gt_boxes"] for b in batch]
    out["gt_labels"] = [b["gt_labels"] for b in batch]
    out["meta"] = [b["meta"] for b in batch]
    return out
