#!/usr/bin/env python3
"""Train & Evaluate Stage-2 v2: K=2 Coarse-to-Fine UG-Vernier Refiner (EMA + Per-Class VRU Anchoring).

Trains Pass 1 (13 bins [-1.8, +1.8]m @0.30m) + Pass 2 (9 bins [-0.48, +0.48]m @0.12m) jointly
on frozen Stage-1 features with exact projection-invariant slope/pitch aug (+-2.5 deg, +-0.8 m)
and SimpleModelEMA(0.990) to break >64% EAA / >84.5% DC on full-slope VoD val.
"""
from __future__ import annotations

import argparse
import copy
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

from scripts.train import SimpleModelEMA, atomic_save_json, atomic_torch_save, move_batch_to_device, seed_everything
from scripts.train_z_refiner import (
    _fast_iou_3d_proxy_torch,
    build_training_proposals_and_targets,
    extract_stage1_features,
    unpack_pillar_points_to_raw,
)
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.vod_eval import VOD_CLASSES, evaluate_vod_predictions
from src.models.confrad4d import build_model
from src.models.z_refiner_v2 import UGVernierRefinerV2


def _stage_loss(
    pb: torch.Tensor,
    dz_logits: torch.Tensor,
    iou_logit: torch.Tensor,
    pr_in: torch.Tensor,
    gb: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    dz_grid: torch.Tensor,
    soft_sigma: float,
    labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    zero = pb.new_tensor(0.0)
    if pos.any():
        pb_p = pb[pos]
        gb_p = gb[pos]
        pr_p = pr_in[pos]
        dz_l = dz_logits[pos]
        lab_p = labels[pos]

        dz_gt = (gb_p[:, 2] - pr_p[:, 2]).clamp(float(dz_grid.min().item()), float(dz_grid.max().item()))
        dists2 = (dz_grid.view(1, -1) - dz_gt.unsqueeze(1)) ** 2
        soft_t = F.softmax(-dists2 / (2.0 * soft_sigma * soft_sigma), dim=-1)
        loss_dz_ce = -(soft_t * F.log_softmax(dz_l, dim=-1)).sum(dim=-1).mean()

        loss_z = F.smooth_l1_loss(pb_p[:, 2], gb_p[:, 2], beta=0.08)
        loss_xy = F.smooth_l1_loss(pb_p[:, 0:2], gb_p[:, 0:2], beta=0.12)
        loss_lw = F.smooth_l1_loss(torch.log(pb_p[:, 3:5].clamp(min=0.2)), torch.log(gb_p[:, 3:5].clamp(min=0.2)), beta=0.08)
        loss_h = F.smooth_l1_loss(torch.log(pb_p[:, 5].clamp(min=0.2)), torch.log(gb_p[:, 5].clamp(min=0.2)), beta=0.08)
        err_yaw = torch.atan2(torch.sin(pb_p[:, 6] - gb_p[:, 6]), torch.cos(pb_p[:, 6] - gb_p[:, 6]))
        loss_yaw = F.smooth_l1_loss(err_yaw, torch.zeros_like(err_yaw), beta=0.08)

        # Anchor regularizer on Cyclist (cls=2) horizontal center so skinny VRUs never drift!
        cyc_m = (lab_p == 2).float()
        if cyc_m.sum() > 0:
            loss_cyc_anc = (((pb_p[:, 0:2] - pr_p[:, 0:2]) ** 2).sum(dim=-1) * cyc_m).sum() / cyc_m.sum().clamp(min=1.0)
        else:
            loss_cyc_anc = zero

        p_bot, p_top = pb_p[:, 2] - 0.5 * pb_p[:, 5], pb_p[:, 2] + 0.5 * pb_p[:, 5]
        g_bot, g_top = gb_p[:, 2] - 0.5 * gb_p[:, 5], gb_p[:, 2] + 0.5 * gb_p[:, 5]
        z_inter = (torch.minimum(p_top, g_top) - torch.maximum(p_bot, g_bot)).clamp(min=0.0)
        z_union = (torch.maximum(p_top, g_top) - torch.minimum(p_bot, g_bot)).clamp(min=1e-4)
        loss_ziou = (1.0 - z_inter / z_union).mean()

        iou_3d_t = _fast_iou_3d_proxy_torch(pb_p.detach(), gb_p.detach())
        loss_iou_pos = F.binary_cross_entropy_with_logits(iou_logit[pos], iou_3d_t)
    else:
        loss_dz_ce = loss_z = loss_xy = loss_lw = loss_h = loss_yaw = loss_ziou = loss_iou_pos = loss_cyc_anc = zero

    loss_iou_neg = F.binary_cross_entropy_with_logits(iou_logit[neg], torch.zeros_like(iou_logit[neg])) if neg.any() else zero
    total = (
        1.5 * loss_dz_ce
        + 4.5 * loss_z
        + 1.0 * loss_xy
        + 1.0 * loss_lw
        + 2.2 * loss_h
        + 1.0 * loss_yaw
        + 2.5 * loss_ziou
        + 1.0 * (loss_iou_pos + 0.5 * loss_iou_neg)
        + 0.40 * loss_cyc_anc
    )
    return {
        "loss": total,
        "loss_dz_ce": loss_dz_ce.detach(),
        "loss_z": loss_z.detach(),
        "loss_h": loss_h.detach(),
        "loss_ziou": loss_ziou.detach(),
        "loss_iou": (loss_iou_pos + 0.5 * loss_iou_neg).detach(),
    }


def compute_v2_loss(out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor], model: UGVernierRefinerV2) -> dict[str, torch.Tensor]:
    pos, neg = tgt["pos_mask"], tgt["neg_mask"]
    gb, lab = tgt["matched_gt"], tgt["prop_labels"]
    l1 = _stage_loss(out["refined_boxes_1"], out["dz_logits_1"], out["iou_logit_1"], tgt["proposals"], gb, pos, neg, model.dz_grid_coarse, 0.25, lab)
    l2 = _stage_loss(out["refined_boxes"], out["dz_logits_2"], out["iou_logit"], out["refined_boxes_1"].detach(), gb, pos, neg, model.dz_grid_fine, 0.12, lab)
    return {
        "loss": 0.65 * l1["loss"] + 1.0 * l2["loss"],
        "loss_z1": l1["loss_z"],
        "loss_z2": l2["loss_z"],
        "loss_h2": l2["loss_h"],
        "loss_ziou2": l2["loss_ziou"],
        "loss_iou2": l2["loss_iou"],
    }


@torch.no_grad()
def evaluate_v2(
    s1_model: nn.Module,
    refiner: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    rescore_betas: tuple[float, ...] = (0.0, 0.20, 0.35),
    use_r2i_corr: bool = True,
) -> dict[str, Any]:
    s1_model.eval()
    refiner.eval()
    recs_by_beta: dict[float, list[dict[str, Any]]] = {b: [] for b in rescore_betas}
    for batch in val_loader:
        batch_dev = move_batch_to_device(batch, device)
        s1_out = extract_stage1_features(s1_model, batch_dev, use_bf16=use_bf16, score_thresh=0.05, topk=150, nms_iou_thresh=0.40, iou_score_alpha=0.40, use_rotated_nms=True)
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
                    prop_b[i, :m], prop_l[i, :m], prop_s[i, :m], prop_g[i, :m] = d["boxes"], d["labels"], d["scores"], d["sigmas"]
            out = refiner(
                proposals=torch.from_numpy(prop_b).to(device), prop_labels=torch.from_numpy(prop_l).to(device),
                prop_scores=torch.from_numpy(prop_s).to(device), prop_sigmas=torch.from_numpy(prop_g).to(device),
                raw_points=raw_pts, pt_mask=pt_mask, f_img=s1_out["f_img"], q_cam=s1_out["q_cam"],
                pred_depth=s1_out["pred_depth"], depth_logits=s1_out["depth_logits"], f_bev=s1_out["f_bev"],
                radar2image=s1_out["r2i_corr"] if use_r2i_corr else batch_dev["radar2image"],
            )
            rb_np = out["refined_boxes"].cpu().numpy()
            ri_np = torch.sigmoid(out["iou_logit"]).cpu().numpy()
        else:
            rb_np = np.zeros((bsz, 0, 7), dtype=np.float32)
            ri_np = np.zeros((bsz, 0), dtype=np.float32)

        for i, d in enumerate(dec_list):
            gt_b, gt_l, meta = batch["gt_boxes"][i].numpy(), batch["gt_labels"][i].numpy(), batch["meta"][i]
            m = len(d["boxes"])
            boxes_r = rb_np[i, :m] if m > 0 else d["boxes"]
            iou_r = np.clip(ri_np[i, :m], 1e-4, 1.0) if m > 0 else d["scores"]
            for beta in rescore_betas:
                sc = d["scores"] if (beta <= 0.0 or m == 0) else ((np.clip(d["scores"], 1e-4, 1.0) ** (1.0 - beta)) * (iou_r ** beta)).astype(np.float32)
                recs_by_beta[beta].append({"gt_boxes": gt_b, "gt_labels": gt_l, "pred_boxes": boxes_r, "pred_labels": d["labels"], "pred_scores": sc, "meta": meta})

    best_beta, best_ev, beta_scores = 0.0, None, {}
    for beta in rescore_betas:
        ev = evaluate_vod_predictions(recs_by_beta[beta], class_names=VOD_CLASSES)
        eaa, dc = float(ev["regions"]["EAA"]["mAP_3D"]), float(ev["regions"]["DC"]["mAP_3D"])
        beta_scores[f"{beta:.2f}"] = {"EAA_3D": eaa, "DC_3D": dc}
        if best_ev is None or eaa > float(best_ev["regions"]["EAA"]["mAP_3D"]):
            best_ev, best_beta = ev, beta
    return {"best_beta": best_beta, "best_eval": best_ev, "beta_sweep": beta_scores}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 v2 K=2 Coarse-to-Fine UG-Vernier Refiner.")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--ema-decay", type=float, default=0.990)
    parser.add_argument("--pitch-aug-deg", type=float, default=2.5)
    parser.add_argument("--z-shift-aug-m", type=float, default=0.8)
    parser.add_argument("--z-prop-jitter-m", type=float, default=1.1)
    parser.add_argument("--max-props", type=int, default=80)
    parser.add_argument("--eval-interval", type=int, default=2)
    parser.add_argument("--eval-z-min", type=float, default=-4.5)
    parser.add_argument("--eval-z-max", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--use-r2i-corr-train", action="store_true", help="Use Stage-1 SO(3)-corrected r2i_corr during Stage-2 training (eliminates train/eval mismatch)")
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
    cfg = copy.deepcopy(ckpt["cfg"]); dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    s1_model = build_model(cfg, arch=ckpt["arch"]).to(device).eval()
    s1_model.load_state_dict(ckpt["model_state"], strict=True)
    for p in s1_model.parameters():
        p.requires_grad_(False)

    pc_s1 = tuple(float(v) for v in dcfg["point_cloud_range"])
    pc_wide = (pc_s1[0], pc_s1[1], min(pc_s1[2], args.eval_z_min), pc_s1[3], pc_s1[4], max(pc_s1[5], args.eval_z_max))
    d_stride = 4 if bool(cfg["model"]["camera_encoder"].get("use_p2_fpn", False)) else 8
    img_hw = (int(dcfg["image_size"][0]), int(dcfg["image_size"][1]))
    in_ch = int(dcfg.get("in_point_ch", 7))
    max_s = 8 if args.smoke_test else None

    train_ds = VoDDataset(root=root, split="train", pc_range=pc_s1, voxel_size=dcfg["voxel_size"], max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"], image_size=img_hw, in_point_ch=in_ch, augment=True, extrinsic_jitter_deg=0.0, camera_degradation_prob=0.0, seed=args.seed, max_samples=max_s, depth_stride=d_stride)
    val_ds = VoDDataset(root=root, split="val", pc_range=pc_wide, voxel_size=dcfg["voxel_size"], max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"], image_size=img_hw, in_point_ch=in_ch, augment=False, seed=args.seed, max_samples=max_s, depth_stride=d_stride)
    nw = 0 if args.smoke_test else args.num_workers
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=nw, collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))

    refiner = UGVernierRefinerV2(
        img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
        bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
        in_point_ch=in_ch, num_classes=3, pc_range=pc_s1, img_hw=img_hw, depth_max_m=pc_s1[3], dropout=args.dropout,
    ).to(device)
    ema = SimpleModelEMA(refiner, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    n_params = sum(p.numel() for p in refiner.parameters()) / 1e6
    print(f"[START UG-Vernier v2 K=2] {args.exp_name} | stage1={args.stage1_ckpt} | params={n_params:.3f}M | ema={args.ema_decay} | lr={args.lr} | device={device}", flush=True)

    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(train_loader) * args.epochs), eta_min=args.lr * 0.03)
    exp_dir = args.out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_json({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "params_m": n_params, "stage1_pc_range": pc_s1, "eval_pc_range": pc_wide}, exp_dir / "run_config.json")

    best_eaa, rng = -1.0, np.random.default_rng(args.seed)
    t_all = time.time()
    epochs = 1 if args.smoke_test else args.epochs
    for ep in range(1, epochs + 1):
        t0 = time.time()
        refiner.train()
        loss_sums: dict[str, float] = {}
        steps = 0
        for batch in train_loader:
            batch_dev = move_batch_to_device(batch, device)
            s1_out = extract_stage1_features(s1_model, batch_dev, use_bf16=use_bf16, score_thresh=0.04, topk=96, nms_iou_thresh=0.45, use_rotated_nms=False)
            raw_pts, pt_mask = unpack_pillar_points_to_raw(batch_dev["pillar_points"], batch_dev["pillar_num_pts"], max_pts=3200)
            r2i_train_src = s1_out["r2i_corr"] if args.use_r2i_corr_train else batch_dev["radar2image_clean"]
            tgt = build_training_proposals_and_targets(
                s1_out["decoded"], raw_pts, pt_mask, batch["gt_boxes"], batch["gt_labels"],
                r2i_train_src, max_props=args.max_props,
                pitch_aug_deg=args.pitch_aug_deg, z_shift_aug_m=args.z_shift_aug_m, z_prop_jitter_m=args.z_prop_jitter_m, rng=rng,
            )
            if not tgt["prop_valid"].any():
                continue
            opt.zero_grad(set_to_none=True)
            out = refiner(
                proposals=tgt["proposals"], prop_labels=tgt["prop_labels"], prop_scores=tgt["prop_scores"], prop_sigmas=tgt["prop_sigmas"],
                raw_points=tgt["raw_points"], pt_mask=pt_mask, f_img=s1_out["f_img"], q_cam=s1_out["q_cam"],
                pred_depth=s1_out["pred_depth"], depth_logits=s1_out["depth_logits"], f_bev=s1_out["f_bev"],
                radar2image=tgt["r2i"], proposals_bev_ref=tgt["proposals_bev_ref"],
            )
            losses = compute_v2_loss(out, tgt, refiner)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(refiner)
            for k, v in losses.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + float(v.detach().cpu())
            steps += 1
            if args.smoke_test:
                print(f"[SMOKE V2 OK] loss={losses['loss'].item():.4f} | g_p1={refiner.pass1.dz_score_head.weight.grad.norm().item():.4f} | g_p2={refiner.pass2.dz_score_head.weight.grad.norm().item():.4f} | g_r2={refiner.pass2.ref_out.weight.grad.norm().item():.4f}", flush=True)
                return

        la = {k: round(v / max(steps, 1), 4) for k, v in loss_sums.items()}
        msg = f"[EP {ep:03d}/{epochs:03d}] {time.time()-t0:.1f}s | loss={la.get('loss',0):.4f} (z1={la.get('loss_z1',0):.3f} z2={la.get('loss_z2',0):.3f} h2={la.get('loss_h2',0):.3f} ziou2={la.get('loss_ziou2',0):.3f} iou2={la.get('loss_iou2',0):.3f})"
        if ep % args.eval_interval == 0 or ep == epochs:
            eval_mod = ema.ema if ema is not None else refiner
            ev_res = evaluate_v2(s1_model, eval_mod, val_loader, device, use_bf16)
            r = ev_res["best_eval"]["regions"]
            eaa, dc = float(r["EAA"]["mAP_3D"]), float(r["DC"]["mAP_3D"])
            msg += f" | beta={ev_res['best_beta']:.2f} EAA_3D={eaa:.2f} (Car={r['EAA']['Car']['AP_3D']:.2f} Ped={r['EAA']['Pedestrian']['AP_3D']:.2f} Cyc={r['EAA']['Cyclist']['AP_3D']:.2f}) | DC_3D={dc:.2f} (Car={r['DC']['Car']['AP_3D']:.2f} Ped={r['DC']['Pedestrian']['AP_3D']:.2f}) | sweep={ev_res['beta_sweep']}"
            atomic_save_json(ev_res, exp_dir / f"eval_epoch_{ep:03d}.json")
            if eaa > best_eaa:
                best_eaa = eaa
                atomic_save_json(ev_res, exp_dir / "best_eval.json")
                atomic_torch_save({"refiner_v2_state": {k: v.detach().cpu().clone() for k, v in eval_mod.state_dict().items()}, "stage1_ckpt": str(args.stage1_ckpt), "best_beta": ev_res["best_beta"], "epoch": ep, "cfg": cfg, "eval_pc_range": pc_wide}, exp_dir / "best_refiner.pt")
        print(msg, flush=True)
    print(f"[DONE V2] best_EAA={best_eaa:.3f} | total_min={(time.time()-t_all)/60:.1f}", flush=True)


if __name__ == "__main__":
    main()
