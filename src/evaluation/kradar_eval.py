"""Exact Rotated 3D/BEV IoU Evaluator for K-Radar (7-Weather + Day/Night + IoU=0.3/0.5) & VoD (EAA/DC),
plus Matched Detection Extraction for 0-GPU GUM C-SEB Calibration and Return-Contract CSV Export.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon


WEATHER_ORDER = ["Normal", "Overcast", "Fog", "Rain", "Sleet", "Lightsnow", "Heavysnow"]


def _box_to_bev_polygon(box: np.ndarray) -> Polygon:
    x, y, _, l, w, _, th = [float(v) for v in box]
    c, s = math.cos(th), math.sin(th)
    hl, hw = 0.5 * l, 0.5 * w
    dx = np.array([hl, hl, -hl, -hl])
    dy = np.array([hw, -hw, -hw, hw])
    xs = x + c * dx - s * dy
    ys = y + s * dx + c * dy
    return Polygon(zip(xs, ys))


def rotated_iou_3d_and_bev(boxes_a: np.ndarray, boxes_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact rotated BEV IoU and rotated 3D IoU matrices between boxes_a [M,7] and boxes_b [N,7]."""
    m, n = boxes_a.shape[0], boxes_b.shape[0]
    iou_bev = np.zeros((m, n), dtype=np.float32)
    iou_3d = np.zeros((m, n), dtype=np.float32)
    if m == 0 or n == 0:
        return iou_3d, iou_bev

    # Fast bounding radius pre-filter to skip Shapely on disjoint pairs
    rad_a = 0.5 * np.hypot(boxes_a[:, 3], boxes_a[:, 4])
    rad_b = 0.5 * np.hypot(boxes_b[:, 3], boxes_b[:, 4])
    dist_xy = np.hypot(boxes_a[:, 0:1] - boxes_b[None, :, 0], boxes_a[:, 1:2] - boxes_b[None, :, 1])
    cand_mask = dist_xy < (rad_a[:, None] + rad_b[None, :])
    if not np.any(cand_mask):
        return iou_3d, iou_bev

    polys_a: dict[int, Polygon] = {}
    polys_b: dict[int, Polygon] = {}
    area_a = boxes_a[:, 3] * boxes_a[:, 4]
    area_b = boxes_b[:, 3] * boxes_b[:, 4]
    vol_a = area_a * boxes_a[:, 5]
    vol_b = area_b * boxes_b[:, 5]

    za_min = boxes_a[:, 2] - 0.5 * boxes_a[:, 5]
    za_max = boxes_a[:, 2] + 0.5 * boxes_a[:, 5]
    zb_min = boxes_b[:, 2] - 0.5 * boxes_b[:, 5]
    zb_max = boxes_b[:, 2] + 0.5 * boxes_b[:, 5]

    ii, jj = np.where(cand_mask)
    for i, j in zip(ii.tolist(), jj.tolist()):
        pa = polys_a.get(i)
        if pa is None:
            pa = _box_to_bev_polygon(boxes_a[i])
            polys_a[i] = pa
        pb = polys_b.get(j)
        if pb is None:
            pb = _box_to_bev_polygon(boxes_b[j])
            polys_b[j] = pb
        inter_area = pa.intersection(pb).area
        if inter_area <= 0.0:
            continue
        union_area = max(float(area_a[i] + area_b[j]) - inter_area, 1e-6)
        iou_bev[i, j] = inter_area / union_area

        iz = max(0.0, min(float(za_max[i]), float(zb_max[j])) - max(float(za_min[i]), float(zb_min[j])))
        if iz > 0.0:
            inter_vol = inter_area * iz
            union_vol = max(float(vol_a[i] + vol_b[j]) - inter_vol, 1e-6)
            iou_3d[i, j] = inter_vol / union_vol

    return iou_3d, iou_bev


def compute_ap_r11(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard PASCAL VOC / KITTI R11 average precision (percentage in [0, 100])."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_pts = np.linspace(0.0, 1.0, 11)
    ap = 0.0
    for r in recall_pts:
        idx = np.where(mrec >= r)[0]
        ap += float(mpre[idx[0]]) if len(idx) > 0 else 0.0
    return 100.0 * ap / 11.0


def compute_ap_r40(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard KITTI / K-Radar R40 average precision (percentage in [0, 100])."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_pts = np.linspace(1.0 / 40.0, 1.0, 40)
    ap = 0.0
    for r in recall_pts:
        idx = np.where(mrec >= r)[0]
        ap += float(mpre[idx[0]]) if len(idx) > 0 else 0.0
    return 100.0 * ap / 40.0


def evaluate_class_subset(
    frame_records: list[dict[str, Any]],
    class_id: int,
    iou_thr: float,
    metric_type: str = "AP_3D",
) -> dict[str, float]:
    """Compute R40 AP, ATE (m), and AOE (deg) for one class over a list of frame records."""
    all_preds: list[tuple[float, int, np.ndarray]] = []
    gt_by_frame: dict[int, np.ndarray] = {}
    matched_by_frame: dict[int, np.ndarray] = {}
    total_gt = 0

    for fidx, rec in enumerate(frame_records):
        gt_m = rec["gt_labels"] == class_id
        gt_b = rec["gt_boxes"][gt_m]
        gt_by_frame[fidx] = gt_b
        matched_by_frame[fidx] = np.zeros(len(gt_b), dtype=bool)
        total_gt += len(gt_b)

        p_m = rec["pred_labels"] == class_id
        p_b = rec["pred_boxes"][p_m]
        p_s = rec["pred_scores"][p_m]
        for b, s in zip(p_b, p_s):
            all_preds.append((float(s), fidx, b))

    if total_gt == 0:
        return {"ap": float("nan"), "ap_r11": float("nan"), "num_gt": 0, "num_tp": 0, "ate_m": float("nan"), "aoe_deg": float("nan")}

    all_preds.sort(key=lambda x: -x[0])
    tp = np.zeros(len(all_preds), dtype=np.float32)
    fp = np.zeros(len(all_preds), dtype=np.float32)
    ates: list[float] = []
    aoes: list[float] = []

    for i, (_, fidx, pbox) in enumerate(all_preds):
        gt_b = gt_by_frame[fidx]
        if len(gt_b) == 0:
            fp[i] = 1.0
            continue
        iou3d, ioubev = rotated_iou_3d_and_bev(pbox[None, :], gt_b)
        ious = iou3d[0] if metric_type == "AP_3D" else ioubev[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thr and not matched_by_frame[fidx][best_j]:
            tp[i] = 1.0
            matched_by_frame[fidx][best_j] = True
            err_xyz = pbox[:3] - gt_b[best_j, :3]
            ates.append(float(np.linalg.norm(err_xyz)))
            dth = math.atan2(math.sin(pbox[6] - gt_b[best_j, 6]), math.cos(pbox[6] - gt_b[best_j, 6]))
            aoes.append(abs(math.degrees(dth)))
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(total_gt, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
    ap = compute_ap_r40(recalls, precisions)
    ap_r11 = compute_ap_r11(recalls, precisions)
    return {
        "ap": round(ap, 3),
        "ap_r11": round(ap_r11, 3),
        "num_gt": int(total_gt),
        "num_tp": int(tp.sum()),
        "ate_m": round(float(np.mean(ates)), 4) if ates else float("nan"),
        "aoe_deg": round(float(np.mean(aoes)), 3) if aoes else float("nan"),
    }


def evaluate_kradar_predictions(
    frame_records: list[dict[str, Any]],
    class_names: list[str] = ("Sedan", "Bus or Truck"),
    iou_thresholds: list[float] = (0.3, 0.5),
) -> dict[str, Any]:
    """Full K-Radar benchmark report across Total, 7 weather conditions, Day/Night, IoU=0.3/0.5, AP_3D/AP_BEV."""
    by_weather: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in frame_records:
        by_weather[rec["meta"].get("weather", "Unknown")].append(rec)
        by_tod[rec["meta"].get("capture_time", "unknown")].append(rec)

    results: dict[str, Any] = {"num_frames": len(frame_records), "metrics": {}}
    for iou_thr in iou_thresholds:
        for mtype in ("AP_3D", "AP_BEV"):
            key = f"{mtype}@{iou_thr:.1f}"
            results["metrics"][key] = {}
            cls_totals = []
            cls_totals_r11 = []
            for cid, cname in enumerate(class_names):
                tot_res = evaluate_class_subset(frame_records, cid, iou_thr, mtype)
                weather_res = {}
                weather_res_r11 = {}
                for w in WEATHER_ORDER:
                    w_recs = by_weather.get(w, [])
                    if w_recs:
                        w_sub = evaluate_class_subset(w_recs, cid, iou_thr, mtype)
                        weather_res[w] = w_sub["ap"]
                        weather_res_r11[w] = w_sub["ap_r11"]
                    else:
                        weather_res[w] = float("nan")
                        weather_res_r11[w] = float("nan")
                tod_res = {}
                tod_res_r11 = {}
                for tod, recs in sorted(by_tod.items()):
                    t_sub = evaluate_class_subset(recs, cid, iou_thr, mtype)
                    tod_res[tod] = t_sub["ap"]
                    tod_res_r11[tod] = t_sub["ap_r11"]
                results["metrics"][key][cname] = {
                    "total": tot_res["ap"],
                    "total_r11": tot_res["ap_r11"],
                    "ate_m": tot_res["ate_m"],
                    "aoe_deg": tot_res["aoe_deg"],
                    "num_gt": tot_res["num_gt"],
                    "num_tp": tot_res["num_tp"],
                    "by_weather": weather_res,
                    "by_weather_r11": weather_res_r11,
                    "by_time": tod_res,
                    "by_time_r11": tod_res_r11,
                }
                if not math.isnan(tot_res["ap"]):
                    cls_totals.append(tot_res["ap"])
                if not math.isnan(tot_res["ap_r11"]):
                    cls_totals_r11.append(tot_res["ap_r11"])
            results["metrics"][key]["mAP_2cls"] = round(float(np.mean(cls_totals)), 3) if cls_totals else 0.0
            results["metrics"][key]["mAP_2cls_r11"] = round(float(np.mean(cls_totals_r11)), 3) if cls_totals_r11 else 0.0

    # Aggregate 7-weather gating telemetry if present
    g_r_by_weather: dict[str, list[float]] = defaultdict(list)
    for rec in frame_records:
        if "g_r_mean" in rec:
            g_r_by_weather[rec["meta"].get("weather", "Unknown")].append(float(rec["g_r_mean"]))
    if g_r_by_weather:
        results["weather_gating"] = {
            w: {
                "g_r_mean": round(float(np.mean(g_r_by_weather[w])), 4),
                "g_c_mean": round(1.0 - float(np.mean(g_r_by_weather[w])), 4),
                "n_frames": len(g_r_by_weather[w]),
            }
            for w in WEATHER_ORDER
            if w in g_r_by_weather
        }
    return results


def extract_matched_pairs_for_conformal(
    frame_records: list[dict[str, Any]],
    match_iou_thr: float = 0.3,
) -> dict[str, np.ndarray]:
    """Match TP detections to GT boxes per frame & class and return compact arrays for 0-GPU C-SEB."""
    pred_centers, gt_centers, sigmas, scores = [], [], [], []
    class_ids, ranges_m, seq_ids, weathers, g_rs, ious_matched = [], [], [], [], [], []

    for rec in frame_records:
        seq_str = str(rec["meta"].get("seq", "0"))
        weather = str(rec["meta"].get("weather", "Unknown"))
        g_r = float(rec.get("g_r_mean", 0.5))

        gt_b = rec["gt_boxes"]
        gt_l = rec["gt_labels"]
        pr_b = rec["pred_boxes"]
        pr_l = rec["pred_labels"]
        pr_s = rec["pred_scores"]
        pr_sig = rec["pred_sigmas"]

        if len(gt_b) == 0 or len(pr_b) == 0:
            continue

        order = np.argsort(-pr_s)
        used_gt = np.zeros(len(gt_b), dtype=bool)
        iou3d, _ = rotated_iou_3d_and_bev(pr_b, gt_b)

        for pi in order.tolist():
            cid = int(pr_l[pi])
            same_cls = np.where((gt_l == cid) & (~used_gt))[0]
            if len(same_cls) == 0:
                continue
            sub_ious = iou3d[pi, same_cls]
            best_local = int(np.argmax(sub_ious))
            best_iou = float(sub_ious[best_local])
            if best_iou >= match_iou_thr:
                gi = int(same_cls[best_local])
                used_gt[gi] = True
                pred_centers.append(pr_b[pi, :3])
                gt_centers.append(gt_b[gi, :3])
                sigmas.append(pr_sig[pi, :3])
                scores.append(float(pr_s[pi]))
                class_ids.append(cid)
                ranges_m.append(float(np.linalg.norm(gt_b[gi, :3])))
                seq_ids.append(seq_str)
                weathers.append(weather)
                g_rs.append(g_r)
                ious_matched.append(best_iou)

    return {
        "pred_xyz": np.asarray(pred_centers, dtype=np.float32).reshape(-1, 3),
        "gt_xyz": np.asarray(gt_centers, dtype=np.float32).reshape(-1, 3),
        "sigma_xyz": np.asarray(sigmas, dtype=np.float32).reshape(-1, 3),
        "scores": np.asarray(scores, dtype=np.float32),
        "class_ids": np.asarray(class_ids, dtype=np.int64),
        "range_m": np.asarray(ranges_m, dtype=np.float32),
        "seq_ids": np.asarray(seq_ids),
        "weathers": np.asarray(weathers),
        "g_r_mean": np.asarray(g_rs, dtype=np.float32),
        "iou_3d": np.asarray(ious_matched, dtype=np.float32),
    }


def export_kradar_table2_csv(
    rows: list[dict[str, Any]],
    out_csv: str | Path,
) -> None:
    """Write Return-Contract compliant metrics/02_main_kradar_7weather.csv."""
    cols = [
        "method", "year", "venue", "modality", "source_type",
        "target_class", "iou_thr", "metric_type",
        "total", "total_std",
        "normal", "overcast", "fog", "rain", "sleet", "lightsnow", "heavysnow",
    ]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
