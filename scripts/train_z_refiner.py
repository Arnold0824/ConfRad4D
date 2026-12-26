#!/usr/bin/env python3
"""Train & Evaluate Stage-2 Decoupled Shift-Equivariant 3D Gaussian-Surface Vernier Refiner (UG-Vernier).

Freezes a razor-sharp Stage-1 checkpoint (e.g., VoD v5 EAA=59.05% / BEV=66.67% or v9),
extracts stride-4 P2 visual features, 48-bin depth probabilities, Q_cam, BEV features, and proposals,
and trains UGVernierRefiner under exact projection-invariant slope/pitch augmentation (+-2.5 deg, +-0.8 m)
to crush the Delft canal bridge z/h gap (Oracle z: +12.89 pp Car / EAA 63.34% / DC 82.37%).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import atomic_save_json, atomic_torch_save, move_batch_to_device, seed_everything
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.kradar_eval import rotated_iou_3d_and_bev
from src.evaluation.vod_eval import VOD_CLASSES, evaluate_vod_predictions
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions
from src.models.z_refiner import UGVernierRefiner


def unpack_pillar_points_to_raw(
    pillar_points: torch.Tensor,
    pillar_num_pts: torch.Tensor,
    max_pts: int = 3200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather valid augmented raw 4D radar points directly from pillar tensors (exact aug parity!)."""
    bsz, n_p, n_pp, c_pt = pillar_points.shape
    device = pillar_points.device
    pt_idx = torch.arange(n_pp, device=device).view(1, 1, n_pp)
    valid = (pt_idx < pillar_num_pts.unsqueeze(-1)).view(bsz, n_p * n_pp)  # [B, P*Np]
    flat_pts = pillar_points.view(bsz, n_p * n_pp, c_pt)

    # Pack valid points toward the front so max_pts keeps 100% of VoD points (global max=3175)
    counts = valid.sum(dim=1)
    n_keep = int(min(max_pts, max(int(counts.max().item()), 1)))
    out_pts = flat_pts.new_zeros((bsz, n_keep, c_pt))
    out_mask = torch.zeros((bsz, n_keep), dtype=torch.bool, device=device)
    for b in range(bsz):
        vp = flat_pts[b][valid[b]]
        m = min(vp.shape[0], n_keep)
        if m > 0:
            out_pts[b, :m] = vp[:m]
            out_mask[b, :m] = True
    return out_pts, out_mask


@torch.no_grad()
def extract_stage1_features(
    s1_model: nn.Module,
    batch_dev: dict[str, Any],
    use_bf16: bool,
    score_thresh: float = 0.04,
    topk: int = 128,
    nms_iou_thresh: float = 0.45,
    iou_score_alpha: float = 0.40,
    use_rotated_nms: bool = True,
) -> dict[str, Any]:
    """Run frozen Stage-1 forward once and expose P2/depth/Q_cam/BEV + decoded proposals."""
    s1_model.eval()
    with torch.amp.autocast(device_type=batch_dev["image"].device.type, dtype=torch.bfloat16, enabled=use_bf16):
        f_r, u_r = s1_model.radar_encoder(
            batch_dev["pillar_points"], batch_dev["pillar_coords"], batch_dev["pillar_num_pts"]
        )
        f_img, q_cam, pred_depth, depth_logits = s1_model.camera_branch(batch_dev["image"], batch_dev["image_01"])
        fus = s1_model.fusion(
            f_r, u_r, f_img, q_cam, pred_depth, batch_dev["radar2image"],
            depth_logits=depth_logits, image_01=batch_dev["image_01"],
        )
        f_bev = s1_model.bev_neck(fus["f_fuse"])
        preds = s1_model.head(f_bev)
        preds["g_r"] = fus["g_r"]

    decoded = decode_center_predictions(
        preds,
        pc_range=s1_model.pc_range,
        score_thresh=score_thresh,
        topk=topk,
        nms_iou_thresh=nms_iou_thresh,
        iou_score_alpha=iou_score_alpha,
        use_rotated_nms=use_rotated_nms,
    )
    return {
        "f_img": f_img.detach().float(),
        "q_cam": q_cam.detach().float(),
        "pred_depth": pred_depth.detach().float(),
        "depth_logits": depth_logits.detach().float() if depth_logits is not None else None,
        "f_bev": f_bev.detach().float(),
        "r2i_corr": fus.get("r2i_corr", batch_dev["radar2image"]).detach().float(),
        "decoded": decoded,
    }


def apply_pitch_z_batch_numpy(
    raw_pts: np.ndarray,
    prop_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    r2i_clean: np.ndarray,
    pitch_deg: float,
    dz_shift: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact projection-invariant slope/pitch + z-shift rigid transform (0.0000 px error)."""
    pr = math.radians(pitch_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    t_pz = np.array(
        [
            [cp, 0.0, sp, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sp, 0.0, cp, dz_shift],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    inv_t = np.linalg.inv(t_pz).astype(np.float32)

    pts_out = raw_pts.copy()
    if pts_out.shape[0] > 0:
        px, pz = pts_out[:, 0].copy(), pts_out[:, 2].copy()
        pts_out[:, 0] = cp * px + sp * pz
        pts_out[:, 2] = -sp * px + cp * pz + dz_shift

    pr_out = prop_boxes.copy()
    if pr_out.shape[0] > 0:
        bx, bz = pr_out[:, 0].copy(), pr_out[:, 2].copy()
        pr_out[:, 0] = cp * bx + sp * bz
        pr_out[:, 2] = -sp * bx + cp * bz + dz_shift

    gt_out = gt_boxes.copy()
    if gt_out.shape[0] > 0:
        gx, gz = gt_out[:, 0].copy(), gt_out[:, 2].copy()
        gt_out[:, 0] = cp * gx + sp * gz
        gt_out[:, 2] = -sp * gx + cp * gz + dz_shift

    r2i_out = (r2i_clean @ inv_t).astype(np.float32)
    return pts_out, pr_out, gt_out, r2i_out


def _fast_bev_iou_matrix_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized axis-aligned-over-rotated-envelope BEV IoU [M, G] (1000x faster than Shapely for train matching)."""
    ax, ay, _, al, aw, _, ath = [boxes_a[:, i : i + 1] for i in range(7)]
    bx, by, _, bl, bw, _, bth = [boxes_b[None, :, i] for i in range(7)]
    arx = 0.5 * (np.abs(al * np.cos(ath)) + np.abs(aw * np.sin(ath)))
    ary = 0.5 * (np.abs(al * np.sin(ath)) + np.abs(aw * np.cos(ath)))
    brx = 0.5 * (np.abs(bl * np.cos(bth)) + np.abs(bw * np.sin(bth)))
    bry = 0.5 * (np.abs(bl * np.sin(bth)) + np.abs(bw * np.cos(bth)))
    ix = np.maximum(0.0, np.minimum(ax + arx, bx + brx) - np.maximum(ax - arx, bx - brx))
    iy = np.maximum(0.0, np.minimum(ay + ary, by + bry) - np.maximum(ay - ary, by - bry))
    inter = ix * iy
    union = np.maximum(4.0 * arx * ary + 4.0 * brx * bry - inter, 1e-6)
    return (inter / union).astype(np.float32)


def _fast_iou_3d_proxy_torch(pb: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU 3D IoU proxy (envelope BEV IoU * exact vertical overlap) for fast training BCE targets."""
    ac, a_s = torch.cos(pb[:, 6]).abs(), torch.sin(pb[:, 6]).abs()
    bc, b_s = torch.cos(gb[:, 6]).abs(), torch.sin(gb[:, 6]).abs()
    arx = 0.5 * (pb[:, 3] * ac + pb[:, 4] * a_s)
    ary = 0.5 * (pb[:, 3] * a_s + pb[:, 4] * ac)
    brx = 0.5 * (gb[:, 3] * bc + gb[:, 4] * b_s)
    bry = 0.5 * (gb[:, 3] * b_s + gb[:, 4] * bc)
    ix = (torch.minimum(pb[:, 0] + arx, gb[:, 0] + brx) - torch.maximum(pb[:, 0] - arx, gb[:, 0] - brx)).clamp(min=0.0)
    iy = (torch.minimum(pb[:, 1] + ary, gb[:, 1] + bry) - torch.maximum(pb[:, 1] - ary, gb[:, 1] - bry)).clamp(min=0.0)
    iz = (
        torch.minimum(pb[:, 2] + 0.5 * pb[:, 5], gb[:, 2] + 0.5 * gb[:, 5])
        - torch.maximum(pb[:, 2] - 0.5 * pb[:, 5], gb[:, 2] - 0.5 * gb[:, 5])
    ).clamp(min=0.0)
    inter = ix * iy * iz
    vol_a = 4.0 * arx * ary * pb[:, 5]
    vol_b = 4.0 * brx * bry * gb[:, 5]
    return (inter / (vol_a + vol_b - inter).clamp(min=1e-4)).clamp(0.0, 1.0)


def build_training_proposals_and_targets(
    decoded_list: list[dict[str, np.ndarray]],
    raw_pts_t: torch.Tensor,
    pt_mask_t: torch.Tensor,
    gt_boxes_list: list[torch.Tensor],
    gt_labels_list: list[torch.Tensor],
    r2i_clean_t: torch.Tensor,
    max_props: int = 80,
    pitch_aug_deg: float = 2.5,
    z_shift_aug_m: float = 0.8,
    z_prop_jitter_m: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Assemble batched proposals (real Stage-1 + jittered GT coverage), apply exact slope/pitch aug,
    and compute same-class rotated BEV matching & targets.
    """
    if rng is None:
        rng = np.random.default_rng()
    bsz = len(decoded_list)
    device = raw_pts_t.device
    n_pts_max = raw_pts_t.shape[1]
    c_pt = raw_pts_t.shape[2]

    pts_out = raw_pts_t.clone()
    r2i_out = r2i_clean_t.float().clone()
    prop_b = np.zeros((bsz, max_props, 7), dtype=np.float32)
    prop_bev_ref = np.zeros((bsz, max_props, 7), dtype=np.float32)
    prop_l = np.zeros((bsz, max_props), dtype=np.int64)
    prop_s = np.zeros((bsz, max_props), dtype=np.float32)
    prop_g = np.zeros((bsz, max_props, 4), dtype=np.float32)
    prop_valid = np.zeros((bsz, max_props), dtype=bool)
    pos_mask = np.zeros((bsz, max_props), dtype=bool)
    neg_mask = np.zeros((bsz, max_props), dtype=bool)
    matched_gt = np.zeros((bsz, max_props, 7), dtype=np.float32)
    matched_bev_iou = np.zeros((bsz, max_props), dtype=np.float32)

    for b in range(bsz):
        dec = decoded_list[b]
        gt_b = gt_boxes_list[b].detach().cpu().numpy().astype(np.float32)
        gt_l = gt_labels_list[b].detach().cpu().numpy().astype(np.int64)
        pr_b = dec["boxes"].astype(np.float32)
        pr_l = dec["labels"].astype(np.int64)
        pr_s = dec["scores"].astype(np.float32)
        pr_g = dec["sigmas"].astype(np.float32)

        # Keep real Stage-1 proposals (up to max_props - gt_add) + mix slight jittered GT for rare steep dz coverage
        use_list_b, use_bev_b, use_l, use_s, use_g = [], [], [], [], []
        if len(pr_b) > 0:
            n_real = min(len(pr_b), max_props - min(len(gt_b), 24))
            for i in range(n_real):
                bx = pr_b[i].copy()
                bref = pr_b[i].copy()
                # Inject controlled vertical error on 50% of real proposals so z-Vernier learns wide +-1.4m snapping
                if rng.random() < 0.50:
                    bx[2] += float(rng.uniform(-z_prop_jitter_m, z_prop_jitter_m))
                use_list_b.append(bx)
                use_bev_b.append(bref)
                use_l.append(int(pr_l[i]))
                use_s.append(float(pr_s[i]))
                use_g.append(pr_g[i])

        # Add up to 24 jittered GT proposals per frame (ensures hard/occluded & bridge slopes always get z supervision!)
        if len(gt_b) > 0 and len(use_list_b) < max_props:
            n_rem = max_props - len(use_list_b)
            gt_ids = rng.permutation(len(gt_b))[: min(len(gt_b), n_rem, 24)]
            for gi in gt_ids:
                gb = gt_b[gi].copy()
                bref = gb.copy()
                gb[0] += float(rng.normal(0.0, 0.14))
                gb[1] += float(rng.normal(0.0, 0.14))
                # Wide uniform z perturbation covers Delft downhill bridges!
                gb[2] += float(rng.uniform(-1.35, 1.35))
                gb[3] *= float(rng.uniform(0.92, 1.08))
                gb[4] *= float(rng.uniform(0.92, 1.08))
                gb[5] *= float(rng.uniform(0.90, 1.10))
                gb[6] += float(rng.normal(0.0, 0.08))
                use_list_b.append(gb)
                use_bev_b.append(bref)
                use_l.append(int(gt_l[gi]))
                use_s.append(float(rng.uniform(0.15, 0.90)))
                use_g.append(np.array([
                    float(rng.uniform(0.15, 0.50)),
                    float(rng.uniform(0.15, 0.50)),
                    float(rng.uniform(0.25, 0.90)),
                    float(rng.uniform(0.05, 0.30)),
                ], dtype=np.float32))

        if not use_list_b:
            continue

        arr_b = np.asarray(use_list_b, dtype=np.float32)
        arr_bev = np.asarray(use_bev_b, dtype=np.float32)
        arr_l = np.asarray(use_l, dtype=np.int64)
        arr_s = np.asarray(use_s, dtype=np.float32)
        arr_g = np.asarray(use_g, dtype=np.float32)
        m_cnt = len(arr_b)

        # Match against GT BEFORE pitch transform (rotated BEV IoU is invariant to pitch? Nearly exact; compute in original!)
        gt_match_b = np.zeros((m_cnt, 7), dtype=np.float32)
        pm = np.zeros(m_cnt, dtype=bool)
        nm = np.zeros(m_cnt, dtype=bool)
        biou_max = np.zeros(m_cnt, dtype=np.float32)
        if len(gt_b) > 0:
            for ci in (0, 1, 2):
                pi = np.where(arr_l == ci)[0]
                gi = np.where(gt_l == ci)[0]
                if len(pi) == 0:
                    continue
                if len(gi) == 0:
                    nm[pi] = True
                    continue
                ious_bev = _fast_bev_iou_matrix_np(arr_b[pi], gt_b[gi])
                best_j = np.argmax(ious_bev, axis=1)
                best_v = ious_bev[np.arange(len(pi)), best_j]
                for k_loc, p_idx in enumerate(pi):
                    v = float(best_v[k_loc])
                    biou_max[p_idx] = v
                    thr_pos = 0.35 if ci == 0 else 0.20
                    if v >= thr_pos:
                        pm[p_idx] = True
                        gt_match_b[p_idx] = gt_b[gi[best_j[k_loc]]]
                    elif v < 0.15:
                        nm[p_idx] = True
        else:
            nm[:] = True

        # Exact projection-invariant slope/pitch + z-shift aug on (raw_pts, arr_b, gt_match_b, r2i_clean)!
        if (pitch_aug_deg > 0.0 or z_shift_aug_m > 0.0) and rng.random() < 0.75:
            p_deg = float(rng.uniform(-pitch_aug_deg, pitch_aug_deg)) if pitch_aug_deg > 0.0 else 0.0
            dz_s = float(rng.uniform(-z_shift_aug_m, z_shift_aug_m)) if z_shift_aug_m > 0.0 else 0.0
            pts_np = pts_out[b].detach().cpu().numpy()
            r2i_np = r2i_out[b].detach().cpu().numpy()
            pts_aug, arr_b_aug, gt_aug, r2i_aug = apply_pitch_z_batch_numpy(
                pts_np, arr_b, gt_match_b, r2i_np, p_deg, dz_s
            )
            pts_out[b] = torch.from_numpy(pts_aug).to(device=device, dtype=raw_pts_t.dtype)
            r2i_out[b] = torch.from_numpy(r2i_aug).to(device=device)
            arr_b = arr_b_aug
            gt_match_b = gt_aug

        prop_b[b, :m_cnt] = arr_b
        prop_bev_ref[b, :m_cnt] = arr_bev
        prop_l[b, :m_cnt] = arr_l
        prop_s[b, :m_cnt] = arr_s
        prop_g[b, :m_cnt] = arr_g
        prop_valid[b, :m_cnt] = True
        pos_mask[b, :m_cnt] = pm
        neg_mask[b, :m_cnt] = nm
        matched_gt[b, :m_cnt] = gt_match_b
        matched_bev_iou[b, :m_cnt] = biou_max

    return {
        "raw_points": pts_out,
        "r2i": r2i_out,
        "proposals": torch.from_numpy(prop_b).to(device),
        "proposals_bev_ref": torch.from_numpy(prop_bev_ref).to(device),
        "prop_labels": torch.from_numpy(prop_l).to(device),
        "prop_scores": torch.from_numpy(prop_s).to(device),
        "prop_sigmas": torch.from_numpy(prop_g).to(device),
        "prop_valid": torch.from_numpy(prop_valid).to(device),
        "pos_mask": torch.from_numpy(pos_mask).to(device),
        "neg_mask": torch.from_numpy(neg_mask).to(device),
        "matched_gt": torch.from_numpy(matched_gt).to(device),
        "matched_bev_iou": torch.from_numpy(matched_bev_iou).to(device),
    }


def compute_vernier_loss(
    out: dict[str, torch.Tensor],
    tgt: dict[str, torch.Tensor],
    dz_grid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Loss: shift-equivariant z-Vernier soft-CE + fine dz L1 + box residual + exact-z 3D IoU + 3D IoU rescoring."""
    ref_b = out["refined_boxes"]
    dz_logits = out["dz_logits"]
    iou_logit = out["iou_logit"]
    pos = tgt["pos_mask"]
    neg = tgt["neg_mask"]
    zero = ref_b.new_tensor(0.0)

    if pos.any():
        pb = ref_b[pos]
        gb = tgt["matched_gt"][pos]
        pr_in = tgt["proposals"][pos]
        dz_l = dz_logits[pos]

        # 1. Soft Gaussian target on shift-equivariant dz Vernier distribution
        dz_gt = (gb[:, 2] - pr_in[:, 2]).clamp(float(dz_grid.min().item()), float(dz_grid.max().item()))
        dists2 = (dz_grid.view(1, -1) - dz_gt.unsqueeze(1)) ** 2
        soft_t = F.softmax(-dists2 / (2.0 * 0.25 * 0.25), dim=-1)
        log_p = F.log_softmax(dz_l, dim=-1)
        loss_dz_ce = -(soft_t * log_p).sum(dim=-1).mean()

        # 2. Direct metric regression loss (z and h heavily prioritized!)
        loss_z = F.smooth_l1_loss(pb[:, 2], gb[:, 2], beta=0.10)
        loss_xy = F.smooth_l1_loss(pb[:, 0:2], gb[:, 0:2], beta=0.15)
        loss_lw = F.smooth_l1_loss(torch.log(pb[:, 3:5].clamp(min=0.2)), torch.log(gb[:, 3:5].clamp(min=0.2)), beta=0.10)
        loss_h = F.smooth_l1_loss(torch.log(pb[:, 5].clamp(min=0.2)), torch.log(gb[:, 5].clamp(min=0.2)), beta=0.10)
        err_yaw = torch.atan2(torch.sin(pb[:, 6] - gb[:, 6]), torch.cos(pb[:, 6] - gb[:, 6]))
        loss_yaw = F.smooth_l1_loss(err_yaw, torch.zeros_like(err_yaw), beta=0.10)

        # 3. Differentiable exact-z 3D IoU loss (reuses BEV intersection proxy * exact differentiable z overlap!)
        # Exact vertical overlap factor:
        p_bot, p_top = pb[:, 2] - 0.5 * pb[:, 5], pb[:, 2] + 0.5 * pb[:, 5]
        g_bot, g_top = gb[:, 2] - 0.5 * gb[:, 5], gb[:, 2] + 0.5 * gb[:, 5]
        z_inter = (torch.minimum(p_top, g_top) - torch.maximum(p_bot, g_bot)).clamp(min=0.0)
        # Approximate rotated BEV overlap via Stage-2 axis-corrected center-delta around matched_bev_iou:
        # Better: exact z-height IoU directly drives z AND h into optimal 3D IoU alignment!
        z_union = (torch.maximum(p_top, g_top) - torch.minimum(p_bot, g_bot)).clamp(min=1e-4)
        z_iou = z_inter / z_union
        # Vectorized GPU 3D IoU proxy target for rescoring BCE (0 Shapely CPU overhead in training loop!)
        iou_3d_t = _fast_iou_3d_proxy_torch(pb.detach(), gb.detach())

        loss_ziou = (1.0 - z_iou).mean()
        loss_iou_pos = F.binary_cross_entropy_with_logits(iou_logit[pos], iou_3d_t)
    else:
        loss_dz_ce = loss_z = loss_xy = loss_lw = loss_h = loss_yaw = loss_ziou = loss_iou_pos = zero

    if neg.any():
        loss_iou_neg = F.binary_cross_entropy_with_logits(iou_logit[neg], torch.zeros_like(iou_logit[neg]))
    else:
        loss_iou_neg = zero

    total = (
        1.5 * loss_dz_ce
        + 4.0 * loss_z
        + 1.0 * loss_xy
        + 1.0 * loss_lw
        + 2.0 * loss_h
        + 1.0 * loss_yaw
        + 2.0 * loss_ziou
        + 1.0 * (loss_iou_pos + 0.5 * loss_iou_neg)
    )
    return {
        "loss": total,
        "loss_dz_ce": loss_dz_ce.detach(),
        "loss_z": loss_z.detach(),
        "loss_h": loss_h.detach(),
        "loss_ziou": loss_ziou.detach(),
        "loss_iou": (loss_iou_pos + 0.5 * loss_iou_neg).detach(),
    }


@torch.no_grad()
def evaluate_refiner(
    s1_model: nn.Module,
    refiner: UGVernierRefiner,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    score_thresh: float = 0.05,
    topk: int = 150,
    nms_iou_thresh: float = 0.40,
    iou_score_alpha: float = 0.40,
    use_rotated_nms: bool = True,
    rescore_betas: tuple[float, ...] = (0.0, 0.25, 0.40),
    max_batches: int | None = None,
) -> dict[str, Any]:
    s1_model.eval()
    refiner.eval()
    # Collect Stage-1 & Stage-2 predictions across all val frames for exact beta sweep at zero extra forward cost!
    records_s1 = []
    records_by_beta: dict[float, list[dict[str, Any]]] = {b: [] for b in rescore_betas}

    for bi, batch in enumerate(val_loader):
        batch_dev = move_batch_to_device(batch, device)
        s1_out = extract_stage1_features(
            s1_model,
            batch_dev,
            use_bf16=use_bf16,
            score_thresh=score_thresh,
            topk=topk,
            nms_iou_thresh=nms_iou_thresh,
            iou_score_alpha=iou_score_alpha,
            use_rotated_nms=use_rotated_nms,
        )
        raw_pts, pt_mask = unpack_pillar_points_to_raw(batch_dev["pillar_points"], batch_dev["pillar_num_pts"], max_pts=3200)
        dec_list = s1_out["decoded"]
        bsz = len(dec_list)
        m_max = max((len(d["boxes"]) for d in dec_list), default=0)

        if m_max > 0:
            prop_b = np.zeros((bsz, m_max, 7), dtype=np.float32)
            prop_l = np.zeros((bsz, m_max), dtype=np.int64)
            prop_s = np.zeros((bsz, m_max), dtype=np.float32)
            prop_g = np.zeros((bsz, m_max, 4), dtype=np.float32)
            for i, d in enumerate(dec_list):
                m = len(d["boxes"])
                if m > 0:
                    prop_b[i, :m] = d["boxes"]
                    prop_l[i, :m] = d["labels"]
                    prop_s[i, :m] = d["scores"]
                    prop_g[i, :m] = d["sigmas"]
            ref_out = refiner(
                proposals=torch.from_numpy(prop_b).to(device),
                prop_labels=torch.from_numpy(prop_l).to(device),
                prop_scores=torch.from_numpy(prop_s).to(device),
                prop_sigmas=torch.from_numpy(prop_g).to(device),
                raw_points=raw_pts,
                pt_mask=pt_mask,
                f_img=s1_out["f_img"],
                q_cam=s1_out["q_cam"],
                pred_depth=s1_out["pred_depth"],
                depth_logits=s1_out["depth_logits"],
                f_bev=s1_out["f_bev"],
                radar2image=s1_out["r2i_corr"],
            )
            rb_np = ref_out["refined_boxes"].cpu().numpy()
            ri_np = torch.sigmoid(ref_out["iou_logit"]).cpu().numpy()
        else:
            rb_np = np.zeros((bsz, 0, 7), dtype=np.float32)
            ri_np = np.zeros((bsz, 0), dtype=np.float32)

        for i, d in enumerate(dec_list):
            gt_b = batch["gt_boxes"][i].numpy()
            gt_l = batch["gt_labels"][i].numpy()
            meta = batch["meta"][i]
            records_s1.append(
                {
                    "gt_boxes": gt_b,
                    "gt_labels": gt_l,
                    "pred_boxes": d["boxes"],
                    "pred_labels": d["labels"],
                    "pred_scores": d["scores"],
                    "meta": meta,
                }
            )
            m = len(d["boxes"])
            boxes_r = rb_np[i, :m] if m > 0 else d["boxes"]
            iou_r = np.clip(ri_np[i, :m], 1e-4, 1.0) if m > 0 else d["scores"]
            for beta in rescore_betas:
                if beta <= 0.0 or m == 0:
                    sc = d["scores"]
                else:
                    sc = (np.clip(d["scores"], 1e-4, 1.0) ** (1.0 - beta)) * (iou_r ** beta)
                records_by_beta[beta].append(
                    {
                        "gt_boxes": gt_b,
                        "gt_labels": gt_l,
                        "pred_boxes": boxes_r,
                        "pred_labels": d["labels"],
                        "pred_scores": sc.astype(np.float32),
                        "meta": meta,
                    }
                )
        if max_batches is not None and (bi + 1) >= max_batches:
            break

    s1_ev = evaluate_vod_predictions(records_s1, class_names=VOD_CLASSES) if len(rescore_betas) == 1 else {"regions": {"EAA": {"mAP_3D": -1.0}, "DC": {"mAP_3D": -1.0}}}
    best_beta = 0.0
    best_ev = None
    beta_scores = {}
    for beta in rescore_betas:
        ev = evaluate_vod_predictions(records_by_beta[beta], class_names=VOD_CLASSES)
        eaa = float(ev["regions"]["EAA"]["mAP_3D"])
        dc = float(ev["regions"]["DC"]["mAP_3D"])
        beta_scores[f"{beta:.2f}"] = {"EAA_3D": eaa, "DC_3D": dc}
        if best_ev is None or eaa > float(best_ev["regions"]["EAA"]["mAP_3D"]):
            best_ev = ev
            best_beta = beta
    return {
        "stage1_eval": s1_ev,
        "best_beta": best_beta,
        "best_eval": best_ev,
        "beta_sweep": beta_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 UG-Vernier Refiner on frozen VoD Stage-1.")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--wd", type=float, default=0.02)
    parser.add_argument("--pitch-aug-deg", type=float, default=2.5)
    parser.add_argument("--z-shift-aug-m", type=float, default=0.8)
    parser.add_argument("--z-prop-jitter-m", type=float, default=1.0)
    parser.add_argument("--max-props", type=int, default=80)
    parser.add_argument("--eval-interval", type=int, default=2)
    parser.add_argument("--eval-z-min", type=float, default=-4.5)
    parser.add_argument("--eval-z-max", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--use-r2i-corr-train", action="store_true", help="Use Stage-1 SO(3)-corrected r2i_corr during Stage-2 training")
    parser.add_argument("--skip-ep0-check", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    ckpt = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["cfg"])
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    s1_model = build_model(cfg, arch=ckpt["arch"]).to(device)
    s1_model.load_state_dict(ckpt["model_state"], strict=True)
    s1_model.eval()
    for p in s1_model.parameters():
        p.requires_grad_(False)

    # Widen eval/train ROI z range so hard bridge downhill vehicles (-4.37m) are NEVER dropped!
    pc_range_s1 = tuple(float(v) for v in dcfg["point_cloud_range"])
    pc_range_wide = (pc_range_s1[0], pc_range_s1[1], min(pc_range_s1[2], args.eval_z_min), pc_range_s1[3], pc_range_s1[4], max(pc_range_s1[5], args.eval_z_max))
    # Keep voxel_size z aligned with pc_range_s1 for Stage-1 pillarization (Stage-1 anchors unchanged!)
    d_stride = 4 if bool(cfg["model"]["camera_encoder"].get("use_p2_fpn", False)) else 8
    img_hw = (int(dcfg["image_size"][0]), int(dcfg["image_size"][1]))
    in_ch = int(dcfg.get("in_point_ch", 7))

    # NOTE: Disable Stage-1 image/ext jitter during Stage-2 training so Stage-1 features stay crisp;
    # exact slope/pitch + z-shift aug happens on (raw_pts, proposals, gt, r2i) inside the loop!
    max_s = 8 if args.smoke_test else None
    train_ds = VoDDataset(
        root=root, split="train", pc_range=pc_range_s1, voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=img_hw, in_point_ch=in_ch, augment=True,
        extrinsic_jitter_deg=0.0, camera_degradation_prob=0.0, seed=args.seed, max_samples=max_s, depth_stride=d_stride,
    )
    val_ds = VoDDataset(
        root=root, split="val", pc_range=pc_range_wide, voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=img_hw, in_point_ch=in_ch, augment=False, seed=args.seed, max_samples=max_s, depth_stride=d_stride,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0 if args.smoke_test else args.num_workers, collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"), persistent_workers=(not args.smoke_test and args.num_workers > 0), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0 if args.smoke_test else args.num_workers, collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"), persistent_workers=(not args.smoke_test and args.num_workers > 0))

    img_ch = int(cfg["model"]["camera_encoder"].get("fpn_channels", 128))
    bev_ch = int(cfg["model"]["radar_encoder"].get("bev_channels", 128))
    refiner = UGVernierRefiner(
        img_ch=img_ch, bev_ch=bev_ch, in_point_ch=in_ch, num_classes=3,
        pc_range=pc_range_s1, img_hw=img_hw, depth_max_m=pc_range_s1[3],
    ).to(device)
    n_params = sum(p.numel() for p in refiner.parameters()) / 1e6
    print(f"[START UG-Vernier] {args.exp_name} | stage1={args.stage1_ckpt} | params={n_params:.3f}M | device={device} | bf16={use_bf16}", flush=True)

    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = max(1, len(train_loader) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.02)

    exp_dir = args.out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_json({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "stage1_pc_range": pc_range_s1, "eval_pc_range": pc_range_wide, "refiner_params_m": n_params}, exp_dir / "run_config.json")

    best_eaa = -1.0
    rng = np.random.default_rng(args.seed)
    t_all = time.time()

    # Epoch-0 exact Stage-1 verification (should reproduce Stage-1 exactly!)
    if not args.smoke_test and not args.skip_ep0_check:
        ev0 = evaluate_refiner(s1_model, refiner, val_loader, device, use_bf16, rescore_betas=(0.0,), max_batches=None)
        s1r = ev0["stage1_eval"]["regions"]
        r0 = ev0["best_eval"]["regions"]
        print(f"  [EP 000 PARITY CHECK] Stage1 EAA={s1r['EAA']['mAP_3D']:.2f} DC={s1r['DC']['mAP_3D']:.2f} BEV={s1r['EAA']['mAP_BEV']:.2f} | InitRefiner EAA={r0['EAA']['mAP_3D']:.2f} DC={r0['DC']['mAP_3D']:.2f}", flush=True)

    epochs = 1 if args.smoke_test else args.epochs
    for ep in range(1, epochs + 1):
        t0 = time.time()
        refiner.train()
        loss_sums: dict[str, float] = {}
        steps = 0
        for batch in train_loader:
            batch_dev = move_batch_to_device(batch, device)
            s1_out = extract_stage1_features(
                s1_model, batch_dev, use_bf16=use_bf16,
                score_thresh=0.04, topk=96, nms_iou_thresh=0.45, use_rotated_nms=False,
            )
            raw_pts, pt_mask = unpack_pillar_points_to_raw(batch_dev["pillar_points"], batch_dev["pillar_num_pts"], max_pts=3200)
            r2i_train_src = s1_out["r2i_corr"] if args.use_r2i_corr_train else batch_dev["radar2image_clean"]
            tgt = build_training_proposals_and_targets(
                s1_out["decoded"], raw_pts, pt_mask, batch["gt_boxes"], batch["gt_labels"],
                r2i_train_src, max_props=args.max_props,
                pitch_aug_deg=args.pitch_aug_deg, z_shift_aug_m=args.z_shift_aug_m,
                z_prop_jitter_m=args.z_prop_jitter_m, rng=rng,
            )
            if not tgt["prop_valid"].any():
                continue

            opt.zero_grad(set_to_none=True)
            out = refiner(
                proposals=tgt["proposals"],
                prop_labels=tgt["prop_labels"],
                prop_scores=tgt["prop_scores"],
                prop_sigmas=tgt["prop_sigmas"],
                raw_points=tgt["raw_points"],
                pt_mask=pt_mask,
                f_img=s1_out["f_img"],
                q_cam=s1_out["q_cam"],
                pred_depth=s1_out["pred_depth"],
                depth_logits=s1_out["depth_logits"],
                f_bev=s1_out["f_bev"],
                radar2image=tgt["r2i"],
                proposals_bev_ref=tgt["proposals_bev_ref"],
            )
            losses = compute_vernier_loss(out, tgt, refiner.dz_grid)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 5.0)
            opt.step()
            sched.step()
            for k, v in losses.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + float(v.detach().cpu())
            steps += 1
            if args.smoke_test and steps >= 1:
                g_ver = refiner.dz_score_head.weight.grad
                g_ref = refiner.ref_out.weight.grad
                print(f"[SMOKE OK] steps={steps} | loss={losses['loss'].item():.4f} | g_dz_head={0.0 if g_ver is None else g_ver.norm().item():.4f} | g_ref_out={0.0 if g_ref is None else g_ref.norm().item():.4f}", flush=True)
                return

        ep_sec = time.time() - t0
        l_avg = {k: round(v / max(steps, 1), 4) for k, v in loss_sums.items()}
        msg = f"[EP {ep:03d}/{epochs:03d}] {ep_sec:.1f}s | loss={l_avg.get('loss', 0):.4f} (dz_ce={l_avg.get('loss_dz_ce',0):.3f} z={l_avg.get('loss_z',0):.3f} h={l_avg.get('loss_h',0):.3f} ziou={l_avg.get('loss_ziou',0):.3f} iou={l_avg.get('loss_iou',0):.3f})"

        if ep % args.eval_interval == 0 or ep == epochs:
            ev_res = evaluate_refiner(s1_model, refiner, val_loader, device, use_bf16)
            bev_r = ev_res["best_eval"]["regions"]
            eaa = float(bev_r["EAA"]["mAP_3D"])
            dc = float(bev_r["DC"]["mAP_3D"])
            car3d = bev_r["EAA"]["Car"]["AP_3D"]
            ped3d = bev_r["EAA"]["Pedestrian"]["AP_3D"]
            cyc3d = bev_r["EAA"]["Cyclist"]["AP_3D"]
            dccar = bev_r["DC"]["Car"]["AP_3D"]
            msg += f" | beta={ev_res['best_beta']:.2f} EAA_3D={eaa:.2f} (Car={car3d:.2f} Ped={ped3d:.2f} Cyc={cyc3d:.2f}) | DC_3D={dc:.2f} (Car={dccar:.2f}) | sweep={ev_res['beta_sweep']}"
            atomic_save_json(ev_res, exp_dir / f"eval_epoch_{ep:03d}.json")
            if eaa > best_eaa:
                best_eaa = eaa
                atomic_save_json(ev_res, exp_dir / "best_eval.json")
                atomic_torch_save({"refiner_state": {k: v.detach().cpu().clone() for k, v in refiner.state_dict().items()}, "stage1_ckpt": str(args.stage1_ckpt), "best_beta": ev_res["best_beta"], "epoch": ep, "cfg": cfg, "eval_pc_range": pc_range_wide}, exp_dir / "best_refiner.pt")
        print(msg, flush=True)
    print(f"[DONE] best_EAA={best_eaa:.3f} | total_min={(time.time()-t_all)/60:.1f}", flush=True)


if __name__ == "__main__":
    main()
