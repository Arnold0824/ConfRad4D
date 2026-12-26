"""Deterministic, TensorRT-friendly 4D radar point cloud pillarization and sparse depth projection.

Uses Numba JIT (CPU) for ~1 ms/frame voxelization with strictly static output tensor shapes:
- pillar_points: [max_pillars, max_points_per_pillar, C] float32
- pillar_coords: [max_pillars, 2] int32  (gy, gx) in [0, H_bev) x [0, W_bev)
- pillar_num_pts: [max_pillars] int32
- num_valid_pillars: int
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - fallback if numba missing on dev laptop
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@njit(cache=True)
def _voxelize_pillars_numba(
    points: np.ndarray,
    x_min: float,
    y_min: float,
    z_min: float,
    x_max: float,
    y_max: float,
    z_max: float,
    vx: float,
    vy: float,
    grid_x: int,
    grid_y: int,
    max_pillars: int,
    max_pts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    c_dim = points.shape[1]
    pillar_points = np.zeros((max_pillars, max_pts, c_dim), dtype=np.float32)
    pillar_coords = np.zeros((max_pillars, 2), dtype=np.int32)
    pillar_num_pts = np.zeros((max_pillars,), dtype=np.int32)
    grid_to_pillar = np.full((grid_y, grid_x), -1, dtype=np.int32)

    n_pillars = 0
    n_pts = points.shape[0]
    for i in range(n_pts):
        x = points[i, 0]
        y = points[i, 1]
        z = points[i, 2]
        if x < x_min or x >= x_max or y < y_min or y >= y_max or z < z_min or z >= z_max:
            continue
        gx = int((x - x_min) / vx)
        gy = int((y - y_min) / vy)
        if gx < 0 or gx >= grid_x or gy < 0 or gy >= grid_y:
            continue

        pid = grid_to_pillar[gy, gx]
        if pid == -1:
            if n_pillars >= max_pillars:
                continue
            pid = n_pillars
            grid_to_pillar[gy, gx] = pid
            pillar_coords[pid, 0] = gy
            pillar_coords[pid, 1] = gx
            n_pillars += 1

        cnt = pillar_num_pts[pid]
        if cnt < max_pts:
            for k in range(c_dim):
                pillar_points[pid, cnt, k] = points[i, k]
            pillar_num_pts[pid] = cnt + 1

    return pillar_points, pillar_coords, pillar_num_pts, n_pillars


def pillarize_radar_points(
    points: np.ndarray,
    pc_range: list[float] | tuple[float, ...],
    voxel_size: list[float] | tuple[float, ...],
    max_pillars: int = 12000,
    max_points_per_pillar: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert raw 4D radar point cloud [N, C] into static-capacity pillar tensors.

    BEV convention (consistent with PyTorch NCHW conv2d):
    - W_bev (x-axis, forward): grid_x = round((x_max - x_min) / vx)
    - H_bev (y-axis, lateral): grid_y = round((y_max - y_min) / vy)
    - pillar_coords stores (gy, gx) so BEV map has shape [C, H_bev, W_bev] = [C, grid_y, grid_x].
    """
    x_min, y_min, z_min, x_max, y_max, z_max = [float(v) for v in pc_range]
    vx, vy = float(voxel_size[0]), float(voxel_size[1])
    grid_x = int(round((x_max - x_min) / vx))
    grid_y = int(round((y_max - y_min) / vy))

    pts_f32 = np.ascontiguousarray(points, dtype=np.float32)
    if pts_f32.ndim != 2 or pts_f32.shape[0] == 0:
        c_dim = pts_f32.shape[1] if pts_f32.ndim == 2 else 5
        return (
            np.zeros((max_pillars, max_points_per_pillar, c_dim), dtype=np.float32),
            np.zeros((max_pillars, 2), dtype=np.int32),
            np.zeros((max_pillars,), dtype=np.int32),
            0,
        )

    return _voxelize_pillars_numba(
        pts_f32,
        x_min,
        y_min,
        z_min,
        x_max,
        y_max,
        z_max,
        vx,
        vy,
        grid_x,
        grid_y,
        int(max_pillars),
        int(max_points_per_pillar),
    )


def project_radar_sparse_depth(
    points: np.ndarray,
    radar2image: np.ndarray,
    img_hw: tuple[int, int],
    stride: int = 8,
    d_min: float = 2.0,
    d_max: float = 72.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 4D radar points into a sparse depth map at 1/stride image resolution (LiDAR-free)."""
    h_img, w_img = int(img_hw[0]), int(img_hw[1])
    h_out, w_out = h_img // stride, w_img // stride
    depth_map = np.zeros((1, h_out, w_out), dtype=np.float32)
    depth_mask = np.zeros((1, h_out, w_out), dtype=np.float32)

    if points.shape[0] == 0:
        return depth_map, depth_mask

    xyz = points[:, :3].astype(np.float64)
    hom = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)], axis=1)
    proj = (radar2image.astype(np.float64) @ hom.T).T
    d = proj[:, 2]
    valid = (d >= d_min) & (d <= d_max)
    if not np.any(valid):
        return depth_map, depth_mask

    u = proj[valid, 0] / d[valid]
    v = proj[valid, 1] / d[valid]
    d = d[valid]

    in_img = (u >= 0.0) & (u < w_img) & (v >= 0.0) & (v < h_img)
    if not np.any(in_img):
        return depth_map, depth_mask

    ui = np.clip((u[in_img] / stride).astype(np.int32), 0, w_out - 1)
    vi = np.clip((v[in_img] / stride).astype(np.int32), 0, h_out - 1)
    dv = d[in_img].astype(np.float32)

    # Keep closest radar return per feature-map cell
    buf = np.full((h_out, w_out), 1e6, dtype=np.float32)
    np.minimum.at(buf, (vi, ui), dv)
    valid_cells = buf < 1e5
    depth_map[0, valid_cells] = buf[valid_cells]
    depth_mask[0, valid_cells] = 1.0
    return depth_map, depth_mask


def project_gt_boxes_to_2d_fg_mask(
    boxes_radar: np.ndarray,
    labels: np.ndarray,
    radar2image: np.ndarray,
    img_hw: tuple[int, int],
    stride: int = 4,
    num_classes: int = 3,
) -> np.ndarray:
    """Project 3D radar-frame GT boxes into a dense 2D foreground mask [C, H/stride, W/stride].

    Used strictly as training-only auxiliary supervision for the camera branch (0 ms inference cost, zero LiDAR).
    """
    h_img, w_img = int(img_hw[0]), int(img_hw[1])
    h_out, w_out = h_img // stride, w_img // stride
    mask = np.zeros((num_classes, h_out, w_out), dtype=np.float32)
    if boxes_radar.shape[0] == 0:
        return mask

    r2i = radar2image.astype(np.float64)
    sign_l = np.array([0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5], dtype=np.float64)
    sign_w = np.array([0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5], dtype=np.float64)
    sign_h = np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)

    for i in range(boxes_radar.shape[0]):
        cid = int(labels[i])
        if cid < 0 or cid >= num_classes:
            continue
        x, y, z, l, w, h, yaw = [float(v) for v in boxes_radar[i]]
        c, s = np.cos(yaw), np.sin(yaw)
        lx, ly, lz = sign_l * l, sign_w * w, sign_h * h
        wx = x + c * lx - s * ly
        wy = y + s * lx + c * ly
        wz = z + lz
        hom = np.stack([wx, wy, wz, np.ones(8, dtype=np.float64)], axis=0)  # [4, 8]
        proj = r2i @ hom
        d = proj[2]
        valid = d > 1.0
        if valid.sum() < 2:
            continue
        u = proj[0, valid] / d[valid]
        v = proj[1, valid] / d[valid]
        x1 = int(np.clip(np.floor(np.min(u) / stride), 0, w_out - 1))
        x2 = int(np.clip(np.ceil(np.max(u) / stride), 0, w_out))
        y1 = int(np.clip(np.floor(np.min(v) / stride), 0, h_out - 1))
        y2 = int(np.clip(np.ceil(np.max(v) / stride), 0, h_out))
        # Reject huge clipped behind-camera artifacts
        if x2 <= x1 or y2 <= y1 or (x2 - x1) > int(0.85 * w_out):
            continue
        mask[cid, y1:y2, x1:x2] = 1.0
    return mask
