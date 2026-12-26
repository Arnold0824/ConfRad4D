"""View-of-Delft (VoD) Official-Protocol Evaluator (EAA + DC, R40 AP_3D & AP_BEV)
and Official New Leaderboard Flat-ZIP Submission Exporter.

Matches TU Delft official leaderboard rules verified 2026-12-23:
- Flat .zip archive with 2,247 zero-padded 5-digit .txt files at archive root.
- Columns: type truncated occluded alpha bbox(4) dimensions(h,w,l) location(x,y,z_bottom) rotation_y score
- truncated = -1, occluded = -1, confidence score appended as final column.
- Scored classes: Car (IoU 0.5), Pedestrian (IoU 0.25), Cyclist (IoU 0.25).
- Regions: EAA (Entire Annotated Area) and DC (Driving Corridor: x_cam in [-4, 4], z_cam in [0, 25]).
"""
from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.kradar_eval import compute_ap_r40, rotated_iou_3d_and_bev

VOD_CLASSES = ("Car", "Pedestrian", "Cyclist")
VOD_IOU_THR = {"Car": 0.5, "Pedestrian": 0.25, "Cyclist": 0.25}


def radar_boxes_to_kitti_camera_lines(
    boxes_radar: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    tr_r2c: np.ndarray,
    r0_rect: np.ndarray,
    p2: np.ndarray,
    img_hw_orig: tuple[int, int] = (1216, 1936),
    class_names: tuple[str, ...] = VOD_CLASSES,
) -> list[str]:
    """Convert predicted radar-frame 3D boxes [x,y,z_center,l,w,h,yaw_r] into official VoD submission lines."""
    if boxes_radar.shape[0] == 0:
        return []
    r2c = (r0_rect @ tr_r2c).astype(np.float64)
    h_img, w_img = img_hw_orig
    lines: list[str] = []

    for i in range(boxes_radar.shape[0]):
        cid = int(labels[i])
        if cid < 0 or cid >= len(class_names):
            continue
        cls_name = class_names[cid]
        xr, yr, zr, l, w, h, yaw_r = [float(v) for v in boxes_radar[i]]
        score = float(scores[i])

        # Center in camera rectified coordinates
        pt_c = r2c @ np.array([xr, yr, zr, 1.0], dtype=np.float64)
        xc, yc_center, zc = float(pt_c[0]), float(pt_c[1]), float(pt_c[2])
        if zc <= 0.1:
            continue
        # KITTI/VoD bottom-center y in camera frame (y points down)
        yc_bot = yc_center + 0.5 * h
        # Convert radar yaw back to KITTI rotation_y (inverse of yaw_r = -ry - pi/2)
        ry = -yaw_r - 0.5 * math.pi
        ry = math.atan2(math.sin(ry), math.cos(ry))
        alpha = ry - math.atan2(xc, zc)
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))

        # Project 8 corners to image to fill valid 2D bbox [x1, y1, x2, y2]
        c_ry, s_ry = math.cos(ry), math.sin(ry)
        x_corners = np.array([l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2])
        y_corners = np.array([0, 0, 0, 0, -h, -h, -h, -h])
        z_corners = np.array([w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2])
        xc_c = xc + c_ry * x_corners + s_ry * z_corners
        yc_c = yc_bot + y_corners
        zc_c = zc - s_ry * x_corners + c_ry * z_corners
        valid_z = np.maximum(zc_c, 0.1)
        pts_hom = np.stack([xc_c, yc_c, valid_z, np.ones_like(valid_z)], axis=0)
        proj = p2.astype(np.float64) @ pts_hom
        us = proj[0] / np.maximum(proj[2], 0.1)
        vs = proj[1] / np.maximum(proj[2], 0.1)
        x1 = float(np.clip(np.min(us), 0.0, w_img - 1.0))
        y1 = float(np.clip(np.min(vs), 0.0, h_img - 1.0))
        x2 = float(np.clip(np.max(us), 0.0, w_img - 1.0))
        y2 = float(np.clip(np.max(vs), 0.0, h_img - 1.0))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            x1, y1, x2, y2 = 0.0, 0.0, 10.0, 10.0

        # Format: type truncated(-1) occluded(-1) alpha bbox(4) h w l x y z ry score
        lines.append(
            f"{cls_name} -1 -1 {alpha:.4f} "
            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{h:.4f} {w:.4f} {l:.4f} "
            f"{xc:.4f} {yc_bot:.4f} {zc:.4f} {ry:.4f} {score:.6f}"
        )
    return lines


def _in_driving_corridor(boxes_radar: np.ndarray, tr_r2c: np.ndarray, r0_rect: np.ndarray) -> np.ndarray:
    """VoD Driving Corridor: x_cam in [-4, 4] m, z_cam in [0, 25] m."""
    if boxes_radar.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    r2c = (r0_rect @ tr_r2c).astype(np.float32)
    hom = np.concatenate([boxes_radar[:, :3], np.ones((boxes_radar.shape[0], 1), dtype=np.float32)], axis=1)
    pts_c = (r2c @ hom.T).T
    return (pts_c[:, 0] >= -4.0) & (pts_c[:, 0] <= 4.0) & (pts_c[:, 2] >= 0.0) & (pts_c[:, 2] <= 25.0)


def evaluate_vod_predictions(
    frame_records: list[dict[str, Any]],
    class_names: tuple[str, ...] = VOD_CLASSES,
    iou_thresholds: dict[str, float] = VOD_IOU_THR,
) -> dict[str, Any]:
    """Evaluate VoD validation predictions in both EAA (Entire Annotated Area) and DC (Driving Corridor)."""
    out: dict[str, Any] = {"num_frames": len(frame_records), "regions": {}}
    for region in ("EAA", "DC"):
        reg_res: dict[str, Any] = {}
        ap3d_list, apbev_list = [], []
        for cid, cname in enumerate(class_names):
            iou_thr = float(iou_thresholds[cname])
            for mtype in ("AP_3D", "AP_BEV"):
                all_preds: list[tuple[float, int, np.ndarray]] = []
                gt_by_frame: dict[int, np.ndarray] = {}
                matched_by_frame: dict[int, np.ndarray] = {}
                total_gt = 0
                for fidx, rec in enumerate(frame_records):
                    gt_m = rec["gt_labels"] == cid
                    gt_b = rec["gt_boxes"][gt_m]
                    pr_m = rec["pred_labels"] == cid
                    pr_b = rec["pred_boxes"][pr_m]
                    pr_s = rec["pred_scores"][pr_m]
                    if region == "DC":
                        tr = rec["meta"]["Tr_velo_to_cam"]
                        r0 = rec["meta"]["R0_rect"]
                        gt_b = gt_b[_in_driving_corridor(gt_b, tr, r0)]
                        dc_p = _in_driving_corridor(pr_b, tr, r0)
                        pr_b, pr_s = pr_b[dc_p], pr_s[dc_p]
                    gt_by_frame[fidx] = gt_b
                    matched_by_frame[fidx] = np.zeros(len(gt_b), dtype=bool)
                    total_gt += len(gt_b)
                    for b, s in zip(pr_b, pr_s):
                        all_preds.append((float(s), fidx, b))
                if total_gt == 0:
                    ap = float("nan")
                else:
                    all_preds.sort(key=lambda x: -x[0])
                    tp = np.zeros(len(all_preds), dtype=np.float32)
                    fp = np.zeros(len(all_preds), dtype=np.float32)
                    for i, (_, fidx, pbox) in enumerate(all_preds):
                        gt_b = gt_by_frame[fidx]
                        if len(gt_b) == 0:
                            fp[i] = 1.0
                            continue
                        iou3d, ioubev = rotated_iou_3d_and_bev(pbox[None, :], gt_b)
                        ious = iou3d[0] if mtype == "AP_3D" else ioubev[0]
                        best_j = int(np.argmax(ious))
                        if ious[best_j] >= iou_thr and not matched_by_frame[fidx][best_j]:
                            tp[i] = 1.0
                            matched_by_frame[fidx][best_j] = True
                        else:
                            fp[i] = 1.0
                    tp_c = np.cumsum(tp)
                    fp_c = np.cumsum(fp)
                    ap = compute_ap_r40(tp_c / max(total_gt, 1), tp_c / np.maximum(tp_c + fp_c, 1e-6))
                reg_res.setdefault(cname, {})[mtype] = round(ap, 3) if not math.isnan(ap) else float("nan")
                if not math.isnan(ap):
                    (ap3d_list if mtype == "AP_3D" else apbev_list).append(ap)
        reg_res["mAP_3D"] = round(float(np.mean(ap3d_list)), 3) if ap3d_list else 0.0
        reg_res["mAP_BEV"] = round(float(np.mean(apbev_list)), 3) if apbev_list else 0.0
        out["regions"][region] = reg_res
    gr_vals = [float(rec["g_r_mean"]) for rec in frame_records if "g_r_mean" in rec]
    if gr_vals:
        g_r_avg = float(np.mean(gr_vals))
        out["weather_gating"] = {
            "Urban": {
                "g_r_mean": round(g_r_avg, 4),
                "g_c_mean": round(1.0 - g_r_avg, 4),
                "n_frames": len(gr_vals),
            }
        }
    return out


def write_vod_submission_zip(
    test_frame_ids: list[str],
    predictions_by_fid: dict[str, list[str]],
    out_zip: str | Path,
) -> dict[str, Any]:
    """Package flat official VoD leaderboard .zip (exact frame IDs, 0 folders, 0 macOS metadata)."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(".zip.tmp")
    total_dets = 0
    non_empty = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fid in test_frame_ids:
            assert len(fid) == 5 and fid.isdigit(), f"Invalid VoD frame id: {fid}"
            lines = predictions_by_fid.get(fid, [])
            content = ("\n".join(lines) + "\n") if lines else ""
            if lines:
                non_empty += 1
                total_dets += len(lines)
            zf.writestr(f"{fid}.txt", content)
    tmp.replace(out_zip)
    return {
        "zip_path": str(out_zip),
        "num_files": len(test_frame_ids),
        "non_empty_files": non_empty,
        "total_detections": total_dets,
    }
