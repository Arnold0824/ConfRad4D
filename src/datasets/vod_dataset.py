"""View-of-Delft (VoD) 5-Frame 4D Radar + Front Camera Dataset Adapter (Zero-LiDAR).

Shares the exact same batch dictionary contract as KRadarSlimDataset so all models,
evaluators, conformal calibrators, and ONNX exporters run seamlessly on VoD as soon as
TU Delft grants dataset access (Phase 0.5).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.kradar_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_camera_degradation,
    apply_extrinsic_rotation,
    compute_resize_crop_matrix,
)
from src.datasets.pillarize import pillarize_radar_points, project_gt_boxes_to_2d_fg_mask, project_radar_sparse_depth


VOD_CLASS_TO_ID = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}


def parse_kitti_calib(calib_path: Path) -> dict[str, np.ndarray]:
    data: dict[str, np.ndarray] = {}
    for line in calib_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        vals = np.fromstring(v.strip(), sep=" ", dtype=np.float32)
        if k.strip() == "P2":
            p2 = np.eye(4, dtype=np.float32)
            p2[:3, :4] = vals.reshape(3, 4)
            data["P2"] = p2
        elif k.strip() == "R0_rect":
            r0 = np.eye(4, dtype=np.float32)
            r0[:3, :3] = vals.reshape(3, 3)
            data["R0_rect"] = r0
        elif k.strip() in ("Tr_velo_to_cam", "Tr_radar_to_cam"):
            tr = np.eye(4, dtype=np.float32)
            tr[:3, :4] = vals.reshape(3, 4)
            data["Tr_velo_to_cam"] = tr
    data["radar2image"] = (data["P2"] @ data["R0_rect"] @ data["Tr_velo_to_cam"]).astype(np.float32)
    return data


def parse_vod_label_to_radar(label_path: Path, tr_r2c: np.ndarray, r0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    c2r = np.linalg.inv(r0 @ tr_r2c).astype(np.float32)
    boxes = []
    labels = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 15 or parts[0] not in VOD_CLASS_TO_ID:
            continue
        cid = VOD_CLASS_TO_ID[parts[0]]
        h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
        xc, yc, zc = float(parts[11]), float(parts[12]), float(parts[13])
        ry = float(parts[14])
        # Camera bottom-center -> box center -> radar frame
        pt_c = np.array([xc, yc - h / 2.0, zc, 1.0], dtype=np.float32)
        pt_r = c2r @ pt_c
        yaw_r = -ry - math.pi / 2.0
        boxes.append([pt_r[0], pt_r[1], pt_r[2], l, w, h, yaw_r])
        labels.append(cid)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 7), np.asarray(labels, dtype=np.int64)


class VoDDataset(Dataset):
    """View-of-Delft 5-frame 4D radar + RGB dataset (same batch contract as KRadarSlimDataset)."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        pc_range: tuple[float, ...] = (0.0, -25.6, -3.0, 51.2, 25.6, 2.0),
        voxel_size: tuple[float, ...] = (0.16, 0.16, 5.0),
        max_pillars: int = 16000,
        max_points_per_pillar: int = 32,
        image_size: tuple[int, int] = (512, 832),
        in_point_ch: int = 7,
        augment: bool = False,
        extrinsic_jitter_deg: float = 1.5,
        camera_degradation_prob: float = 0.25,
        seed: int = 20261215,
        stress_extrinsic_deg: tuple[float, float, float] | None = None,
        stress_camera_mode: str | None = None,
        stress_camera_severity: float = 0.0,
        max_samples: int | None = None,
        depth_stride: int = 8,
        aux_2d_fg: bool = False,
        pitch_jitter_deg: float = 0.0,
        z_shift_m: float = 0.0,
        roll_jitter_ratio: float = 0.5,
        camera_blackout_prob: float = 0.0,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.subdir = "testing" if split == "test" else "training"
        self.pc_range = tuple(float(v) for v in pc_range)
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.max_pillars = int(max_pillars)
        self.max_points_per_pillar = int(max_points_per_pillar)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.in_point_ch = int(in_point_ch)
        self.augment = bool(augment)
        self.extrinsic_jitter_deg = float(extrinsic_jitter_deg)
        self.camera_degradation_prob = float(camera_degradation_prob)
        self.base_seed = int(seed)
        self.stress_extrinsic_deg = stress_extrinsic_deg
        self.stress_camera_mode = stress_camera_mode
        self.stress_camera_severity = float(stress_camera_severity)
        self.depth_stride = int(depth_stride)
        self.aux_2d_fg = bool(aux_2d_fg)
        self.pitch_jitter_deg = float(pitch_jitter_deg)
        self.z_shift_m = float(z_shift_m)
        self.roll_jitter_ratio = float(roll_jitter_ratio)
        self.camera_blackout_prob = float(camera_blackout_prob)

        split_file = self.root / "ImageSets" / f"{split}.txt"
        self.frame_ids = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if max_samples is not None and max_samples > 0:
            self.frame_ids = self.frame_ids[: int(max_samples)]
        self.m_pix, self.resize_wh, self.crop_xyxy = compute_resize_crop_matrix((1216, 1936), self.image_size)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        fid = self.frame_ids[idx]
        base = self.root / self.subdir
        pts = np.fromfile(base / "velodyne" / f"{fid}.bin", dtype=np.float32).reshape(-1, 7)
        if self.in_point_ch == 7:
            points = pts.copy()
        else:
            # Keep [x, y, z, RCS, v_r_comp]
            points = pts[:, [0, 1, 2, 3, 5]].copy()

        calib = parse_kitti_calib(base / "calib" / f"{fid}.txt")
        r2i_clean = (self.m_pix @ calib["radar2image"]).astype(np.float32)

        img_bgr = cv2.imread(str(base / "image_2" / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        if img_bgr is None:
            img_bgr = cv2.imread(str(base / "image_2" / f"{fid}.png"), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read VoD image: {base / 'image_2' / fid}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_res = cv2.resize(img_rgb, self.resize_wh, interpolation=cv2.INTER_LINEAR)
        x0c, y0c, x1c, y1c = self.crop_xyxy
        img_crop = img_res[y0c:y1c, x0c:x1c].copy()

        boxes, labels = (
            parse_vod_label_to_radar(base / "label_2" / f"{fid}.txt", calib["Tr_velo_to_cam"], calib["R0_rect"])
            if self.split != "test"
            else (np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        )

        rng = np.random.default_rng() if self.augment else np.random.default_rng(self.base_seed + idx)
        cam_degraded_flag = 0.0
        r2i_input = r2i_clean
        ext_jitter_deg = np.zeros(3, dtype=np.float32)

        if self.augment:
            # Synchronized BEV/image horizontal flip (exact projection invariance!)
            if rng.random() < 0.5:
                points[:, 1] = -points[:, 1]
                if boxes.shape[0] > 0:
                    boxes[:, 1] = -boxes[:, 1]
                    boxes[:, 6] = -boxes[:, 6]
                img_crop = np.ascontiguousarray(img_crop[:, ::-1, :])
                w_out = self.image_size[1]
                m_flip = np.array(
                    [[-1.0, 0.0, float(w_out - 1), 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )
                s_yflip = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
                r2i_clean = (m_flip @ r2i_clean @ s_yflip).astype(np.float32)
                r2i_input = r2i_clean

            # Exact projection-invariant global BEV rotation (±10°) & scale (0.95..1.05) for VoD VRU generalization
            if rng.random() < 0.75:
                rot_rad = math.radians(float(rng.uniform(-10.0, 10.0)))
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
                r2i_input = r2i_clean

            # Exact projection-invariant bridge/slope pitch & z-shift aug (0.0000 px error!)
            # Eliminates overfitting to train mean z (-0.05m) on Delft canal bridges (val down to -4.37m!)
            if (self.pitch_jitter_deg > 0.0 or self.z_shift_m > 0.0) and rng.random() < 0.75:
                pitch_rad = math.radians(float(rng.uniform(-self.pitch_jitter_deg, self.pitch_jitter_deg))) if self.pitch_jitter_deg > 0.0 else 0.0
                dz_aug = float(rng.uniform(-self.z_shift_m, self.z_shift_m)) if self.z_shift_m > 0.0 else 0.0
                cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
                t_pz = np.array(
                    [
                        [cp, 0.0, sp, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [-sp, 0.0, cp, dz_aug],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                if points.shape[0] > 0:
                    px, pz = points[:, 0].copy(), points[:, 2].copy()
                    points[:, 0] = cp * px + sp * pz
                    points[:, 2] = -sp * px + cp * pz + dz_aug
                if boxes.shape[0] > 0:
                    bx, bz = boxes[:, 0].copy(), boxes[:, 2].copy()
                    boxes[:, 0] = cp * bx + sp * bz
                    boxes[:, 2] = -sp * bx + cp * bz + dz_aug
                r2i_clean = (r2i_clean @ np.linalg.inv(t_pz).astype(np.float32)).astype(np.float32)
                r2i_input = r2i_clean

            # Subtle image color jitter (breaks background-tone memorization!)
            if rng.random() < 0.5:
                alpha_c = float(rng.uniform(0.85, 1.15))
                beta_c = float(rng.uniform(-15.0, 15.0))
                img_crop = np.clip(img_crop.astype(np.float32) * alpha_c + beta_c, 0.0, 255.0).astype(np.uint8)

            # Subtle physical RCS / Doppler jitter + random radar point dropout (0..12%, breaks clip overfitting!)
            if rng.random() < 0.5 and points.shape[0] > 32:
                keep_p = float(rng.uniform(0.88, 1.0))
                keep_m = rng.random(points.shape[0]) < keep_p
                if keep_m.sum() >= 32:
                    points = points[keep_m].copy()
            if rng.random() < 0.5 and points.shape[0] > 0:
                points[:, 3] = points[:, 3] + rng.normal(0.0, 0.25, size=points.shape[0]).astype(np.float32)
                points[:, 4] = points[:, 4] + rng.normal(0.0, 0.02, size=points.shape[0]).astype(np.float32)
                if self.in_point_ch >= 6:
                    points[:, 5] = points[:, 5] + rng.normal(0.0, 0.02, size=points.shape[0]).astype(np.float32)

            if self.extrinsic_jitter_deg > 0 and rng.random() < 0.7:
                lim = self.extrinsic_jitter_deg
                yd = float(rng.uniform(-lim, lim))
                pd = float(rng.uniform(-lim, lim))
                rd = float(rng.uniform(-self.roll_jitter_ratio * lim, self.roll_jitter_ratio * lim))
                ext_jitter_deg[:] = (yd, pd, rd)
                r2i_input = apply_extrinsic_rotation(r2i_clean, yd, pd, rd)
            if self.camera_blackout_prob > 0 and rng.random() < self.camera_blackout_prob:
                img_crop, cam_degraded_flag = apply_camera_degradation(img_crop, rng, mode="blackout", severity=1.0)
            elif self.camera_degradation_prob > 0 and rng.random() < self.camera_degradation_prob:
                img_crop, cam_degraded_flag = apply_camera_degradation(img_crop, rng, mode="random")
        else:
            if self.stress_extrinsic_deg is not None:
                ext_jitter_deg[:] = self.stress_extrinsic_deg
                r2i_input = apply_extrinsic_rotation(r2i_clean, *self.stress_extrinsic_deg)
            if self.stress_camera_mode is not None and self.stress_camera_severity > 0.0:
                img_crop, cam_degraded_flag = apply_camera_degradation(
                    img_crop, rng, mode=self.stress_camera_mode, severity=self.stress_camera_severity
                )

        # ROI filter
        if boxes.shape[0] > 0:
            x0, y0, z0, x1, y1, z1 = self.pc_range
            m = (
                (boxes[:, 0] >= x0) & (boxes[:, 0] <= x1)
                & (boxes[:, 1] >= y0) & (boxes[:, 1] <= y1)
                & (boxes[:, 2] >= z0) & (boxes[:, 2] <= z1)
            )
            boxes, labels = boxes[m], labels[m]

        pillar_pts, pillar_coords, pillar_num_pts, num_valid = pillarize_radar_points(
            points, self.pc_range, self.voxel_size, self.max_pillars, self.max_points_per_pillar
        )
        depth_map, depth_mask = project_radar_sparse_depth(
            points, r2i_clean, self.image_size, stride=self.depth_stride, d_max=self.pc_range[3]
        )
        img_01 = np.ascontiguousarray(img_crop.transpose(2, 0, 1), dtype=np.float32) / 255.0
        img_norm = (img_01 - IMAGENET_MEAN) / IMAGENET_STD

        item: dict[str, Any] = {
            "image": torch.from_numpy(img_norm),
            "image_01": torch.from_numpy(img_01),
            "pillar_points": torch.from_numpy(pillar_pts),
            "pillar_coords": torch.from_numpy(pillar_coords),
            "pillar_num_pts": torch.from_numpy(pillar_num_pts),
            "num_valid_pillars": torch.tensor(num_valid, dtype=torch.int32),
            "radar2image": torch.from_numpy(r2i_input),
            "radar2image_clean": torch.from_numpy(r2i_clean),
            "depth_map": torch.from_numpy(depth_map),
            "depth_mask": torch.from_numpy(depth_mask),
            "cam_degraded": torch.tensor(cam_degraded_flag, dtype=torch.float32),
            "ext_jitter_deg": torch.from_numpy(ext_jitter_deg),
            "gt_boxes": torch.from_numpy(boxes),
            "gt_labels": torch.from_numpy(labels),
            "meta": {
                "seq": fid[:3],
                "frame_id": fid,
                "weather": "Urban",
                "Tr_velo_to_cam": calib["Tr_velo_to_cam"],
                "R0_rect": calib["R0_rect"],
                "P2": calib["P2"],
            },
        }
        if self.aux_2d_fg:
            fg_mask = project_gt_boxes_to_2d_fg_mask(
                boxes, labels, r2i_clean, self.image_size, stride=self.depth_stride, num_classes=3
            )
            item["aux_fg_mask"] = torch.from_numpy(fg_mask)
        return item
