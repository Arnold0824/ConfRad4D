#!/usr/bin/env python3
"""Train & Evaluate Stage-2 K=2 UG-Vernier Refiner on K-Radar (seq_train -> seq_cal, Zero Leakage).

Directly targets K-Radar Sedan@0.3 (vs DPFT 56.1%), Sedan@0.5 (29.2% -> 38%+), and Bus@0.3 (60%+)
using the exact same shift-equivariant 3D Gaussian-Surface Vernier physics proven on VoD (+5.55 pp EAA!).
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
    _fast_bev_iou_matrix_np,
    _fast_iou_3d_proxy_torch,
    extract_stage1_features,
    unpack_pillar_points_to_raw,
)
from src.datasets.kradar_dataset import KRadarSlimDataset, kradar_collate_fn
from src.evaluation.kradar_eval import evaluate_kradar_predictions
from src.models.confrad4d import build_model
from src.models.z_refiner_v2 import UGVernierRefinerV2


def build_kr_props_and_targets(
    decoded_list: list[dict[str, np.ndarray]],
    gt_boxes_list: list[torch.Tensor],
    gt_labels_list: list[torch.Tensor],
    device: torch.device,
    max_props: int = 64,
    z_prop_jitter_m: float = 0.45,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    if rng is None:
        rng = np.random.default_rng()
    bsz = len(decoded_list)
    prop_b = np.zeros((bsz, max_props, 7), dtype=np.float32)
    prop_l = np.zeros((bsz, max_props), dtype=np.int64)
    prop_s = np.zeros((bsz, max_props), dtype=np.float32)
    prop_g = np.zeros((bsz, max_props, 4), dtype=np.float32)
    prop_valid = np.zeros((bsz, max_props), dtype=bool)
    pos_mask = np.zeros((bsz, max_props), dtype=bool)
    neg_mask = np.zeros((bsz, max_props), dtype=bool)
    matched_gt = np.zeros((bsz, max_props, 7), dtype=np.float32)

    for b in range(bsz):
        dec = decoded_list[b]
        gt_b = gt_boxes_list[b].detach().cpu().numpy().astype(np.float32)
        gt_l = gt_labels_list[b].detach().cpu().numpy().astype(np.int64)
        pr_b, pr_l, pr_s, pr_g = dec["boxes"], dec["labels"], dec["scores"], dec["sigmas"]

        use_b, use_l, use_s, use_g = [], [], [], []
        if len(pr_b) > 0:
            n_real = min(len(pr_b), max_props - min(len(gt_b), 20))
            for i in range(n_real):
                bx = pr_b[i].copy()
                if rng.random() < 0.50:
                    bx[2] += float(rng.uniform(-z_prop_jitter_m, z_prop_jitter_m))
                    bx[0] += float(rng.normal(0.0, 0.15))
                    bx[1] += float(rng.normal(0.0, 0.15))
                use_b.append(bx)
                use_l.append(int(pr_l[i]))
                use_s.append(float(pr_s[i]))
                use_g.append(pr_g[i])

        if len(gt_b) > 0 and len(use_b) < max_props:
            gt_ids = rng.permutation(len(gt_b))[: min(len(gt_b), max_props - len(use_b), 20)]
            for gi in gt_ids:
                gb = gt_b[gi].copy()
                gb[0] += float(rng.normal(0.0, 0.18))
                gb[1] += float(rng.normal(0.0, 0.18))
                gb[2] += float(rng.uniform(-0.75, 0.75))
                gb[3] *= float(rng.uniform(0.93, 1.07))
                gb[4] *= float(rng.uniform(0.93, 1.07))
                gb[5] *= float(rng.uniform(0.88, 1.12))
                gb[6] += float(rng.normal(0.0, 0.06))
                use_b.append(gb)
                use_l.append(int(gt_l[gi]))
                use_s.append(float(rng.uniform(0.15, 0.90)))
                use_g.append(np.array([float(rng.uniform(0.2, 0.6)), float(rng.uniform(0.2, 0.6)), float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.05, 0.35))], dtype=np.float32))

        if not use_b:
            continue
        arr_b = np.asarray(use_b, dtype=np.float32)
        arr_l = np.asarray(use_l, dtype=np.int64)
        m_cnt = len(arr_b)
        gt_match_b = np.zeros((m_cnt, 7), dtype=np.float32)
        pm = np.zeros(m_cnt, dtype=bool)
        nm = np.zeros(m_cnt, dtype=bool)
        if len(gt_b) > 0:
            for ci in (0, 1):
                pi = np.where(arr_l == ci)[0]
                gi = np.where(gt_l == ci)[0]
                if len(pi) == 0:
                    continue
                if len(gi) == 0:
                    nm[pi] = True
                    continue
                ious = _fast_bev_iou_matrix_np(arr_b[pi], gt_b[gi])
                bj = np.argmax(ious, axis=1)
                bv = ious[np.arange(len(pi)), bj]
                for kl, pidx in enumerate(pi):
                    if float(bv[kl]) >= 0.25:
                        pm[pidx] = True
                        gt_match_b[pidx] = gt_b[gi[bj[kl]]]
                    elif float(bv[kl]) < 0.10:
                        nm[pidx] = True
        else:
            nm[:] = True

        prop_b[b, :m_cnt] = arr_b
        prop_l[b, :m_cnt] = arr_l
        prop_s[b, :m_cnt] = np.asarray(use_s, dtype=np.float32)
        prop_g[b, :m_cnt] = np.asarray(use_g, dtype=np.float32)
        prop_valid[b, :m_cnt] = True
        pos_mask[b, :m_cnt] = pm
        neg_mask[b, :m_cnt] = nm
        matched_gt[b, :m_cnt] = gt_match_b

    return {
        "proposals": torch.from_numpy(prop_b).to(device),
        "prop_labels": torch.from_numpy(prop_l).to(device),
        "prop_scores": torch.from_numpy(prop_s).to(device),
        "prop_sigmas": torch.from_numpy(prop_g).to(device),
        "prop_valid": torch.from_numpy(prop_valid).to(device),
        "pos_mask": torch.from_numpy(pos_mask).to(device),
        "neg_mask": torch.from_numpy(neg_mask).to(device),
        "matched_gt": torch.from_numpy(matched_gt).to(device),
    }


def _kr_stage_loss(pb, dz_logits, iou_logit, pr_in, gb, pos, neg, dz_grid, soft_sigma):
    zero = pb.new_tensor(0.0)
    if pos.any():
        pb_p, gb_p, pr_p, dz_l = pb[pos], gb[pos], pr_in[pos], dz_logits[pos]
        dz_gt = (gb_p[:, 2] - pr_p[:, 2]).clamp(float(dz_grid.min().item()), float(dz_grid.max().item()))
        dists2 = (dz_grid.view(1, -1) - dz_gt.unsqueeze(1)) ** 2
        soft_t = F.softmax(-dists2 / (2.0 * soft_sigma * soft_sigma), dim=-1)
        loss_dz_ce = -(soft_t * F.log_softmax(dz_l, dim=-1)).sum(dim=-1).mean()
        loss_z = F.smooth_l1_loss(pb_p[:, 2], gb_p[:, 2], beta=0.10)
        loss_xy = F.smooth_l1_loss(pb_p[:, 0:2], gb_p[:, 0:2], beta=0.15)
        loss_lw = F.smooth_l1_loss(torch.log(pb_p[:, 3:5].clamp(min=0.3)), torch.log(gb_p[:, 3:5].clamp(min=0.3)), beta=0.10)
        loss_h = F.smooth_l1_loss(torch.log(pb_p[:, 5].clamp(min=0.3)), torch.log(gb_p[:, 5].clamp(min=0.3)), beta=0.10)
        err_yaw = torch.atan2(torch.sin(pb_p[:, 6] - gb_p[:, 6]), torch.cos(pb_p[:, 6] - gb_p[:, 6]))
        loss_yaw = F.smooth_l1_loss(err_yaw, torch.zeros_like(err_yaw), beta=0.08)

        p_bot, p_top = pb_p[:, 2] - 0.5 * pb_p[:, 5], pb_p[:, 2] + 0.5 * pb_p[:, 5]
        g_bot, g_top = gb_p[:, 2] - 0.5 * gb_p[:, 5], gb_p[:, 2] + 0.5 * gb_p[:, 5]
        z_inter = (torch.minimum(p_top, g_top) - torch.maximum(p_bot, g_bot)).clamp(min=0.0)
        z_union = (torch.maximum(p_top, g_top) - torch.minimum(p_bot, g_bot)).clamp(min=1e-4)
        loss_ziou = (1.0 - z_inter / z_union).mean()

        iou_3d_t = _fast_iou_3d_proxy_torch(pb_p.detach(), gb_p.detach())
        loss_iou_pos = F.binary_cross_entropy_with_logits(iou_logit[pos], iou_3d_t)
    else:
        loss_dz_ce = loss_z = loss_xy = loss_lw = loss_h = loss_yaw = loss_ziou = loss_iou_pos = zero
    loss_iou_neg = F.binary_cross_entropy_with_logits(iou_logit[neg], torch.zeros_like(iou_logit[neg])) if neg.any() else zero
    total = 1.5 * loss_dz_ce + 3.5 * loss_z + 2.0 * loss_xy + 1.5 * loss_lw + 2.0 * loss_h + 1.5 * loss_yaw + 2.0 * loss_ziou + 1.0 * (loss_iou_pos + 0.5 * loss_iou_neg)
    return {"loss": total, "loss_z": loss_z.detach(), "loss_xy": loss_xy.detach(), "loss_ziou": loss_ziou.detach()}


@torch.no_grad()
def eval_kr(s1_model, refiner, val_loader, device, use_bf16, class_names, rescore_betas=(0.0, 0.20, 0.35)):
    s1_model.eval(); refiner.eval()
    recs = {b: [] for b in rescore_betas}
    for batch in val_loader:
        bd = move_batch_to_device(batch, device)
        s1o = extract_stage1_features(s1_model, bd, use_bf16=use_bf16, score_thresh=0.05, topk=100, nms_iou_thresh=0.40, iou_score_alpha=0.40, use_rotated_nms=True)
        rp, pm = unpack_pillar_points_to_raw(bd["pillar_points"], bd["pillar_num_pts"], max_pts=4096)
        dl = s1o["decoded"]; bsz = len(dl)
        mm = max((len(d["boxes"]) for d in dl), default=0)
        if mm > 0:
            pb = np.zeros((bsz, mm, 7), np.float32); pl = np.zeros((bsz, mm), np.int64)
            ps = np.zeros((bsz, mm), np.float32); pg = np.zeros((bsz, mm, 4), np.float32)
            for i, d in enumerate(dl):
                m = len(d["boxes"])
                if m > 0: pb[i,:m], pl[i,:m], ps[i,:m], pg[i,:m] = d["boxes"], d["labels"], d["scores"], d["sigmas"]
            out = refiner(torch.from_numpy(pb).to(device), torch.from_numpy(pl).to(device), torch.from_numpy(ps).to(device), torch.from_numpy(pg).to(device), rp, pm, s1o["f_img"], s1o["q_cam"], s1o["pred_depth"], s1o["depth_logits"], s1o["f_bev"], bd["radar2image"])
            rb_np = out["refined_boxes"].cpu().numpy()
            ri_np = torch.sigmoid(out["iou_logit"]).cpu().numpy()
        else:
            rb_np = np.zeros((bsz, 0, 7), np.float32); ri_np = np.zeros((bsz, 0), np.float32)
        for i, d in enumerate(dl):
            m = len(d["boxes"]); br = rb_np[i,:m] if m>0 else d["boxes"]; ir = np.clip(ri_np[i,:m], 1e-4, 1.0) if m>0 else d["scores"]
            for beta in rescore_betas:
                sc = d["scores"] if (beta<=0 or m==0) else ((np.clip(d["scores"], 1e-4, 1.0)**(1-beta))*(ir**beta)).astype(np.float32)
                recs[beta].append({"gt_boxes": batch["gt_boxes"][i].numpy(), "gt_labels": batch["gt_labels"][i].numpy(), "pred_boxes": br, "pred_labels": d["labels"], "pred_scores": sc, "meta": batch["meta"][i]})
    best_b, best_ev, sweep = 0.0, None, {}
    for beta in rescore_betas:
        ev = evaluate_kradar_predictions(recs[beta], class_names=class_names, iou_thresholds=(0.3, 0.5))
        s03 = float(ev["metrics"]["AP_3D@0.3"]["Sedan"]["total"])
        m03 = float(ev["metrics"]["AP_3D@0.3"]["mAP_2cls"])
        s05 = float(ev["metrics"]["AP_3D@0.5"]["Sedan"]["total"])
        sweep[f"{beta:.2f}"] = {"Sedan03": s03, "mAP2_03": m03, "Sedan05": s05}
        if best_ev is None or s03 > float(best_ev["metrics"]["AP_3D@0.3"]["Sedan"]["total"]):
            best_ev, best_b = ev, beta
    return {"best_beta": best_b, "best_eval": best_ev, "sweep": sweep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--exp-name", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--train-split", type=str, default="seq_train")
    ap.add_argument("--val-split", type=str, default="seq_cal")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-stride", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--eval-interval", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--skip-ep0", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    ckpt = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["cfg"]); dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute(): root = PROJECT_ROOT / root
    s1 = build_model(cfg, arch=ckpt["arch"]).to(dev).eval()
    s1_state = ckpt.get("ema_state") or ckpt["model_state"]
    s1.load_state_dict(s1_state, strict=True)
    for p in s1.parameters(): p.requires_grad_(False)

    pc = tuple(float(v) for v in dcfg["point_cloud_range"])
    img_hw = (int(dcfg["image_size"][0]), int(dcfg["image_size"][1]))
    in_ch = int(dcfg.get("in_point_ch", 5))
    classes = list(dcfg["classes"])
    d_stride = 4 if bool(cfg["model"]["camera_encoder"].get("use_p2_fpn", False)) else 8
    max_s = 8 if args.smoke_test else None

    train_ds = KRadarSlimDataset(root=root, split=args.train_split, pc_range=pc, voxel_size=dcfg["voxel_size"], max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"], image_size=img_hw, augment=True, extrinsic_jitter_deg=0.0, camera_degradation_prob=0.0, seed=args.seed, max_samples=max_s, depth_stride=d_stride)
    val_ds = KRadarSlimDataset(root=root, split=args.val_split, pc_range=pc, voxel_size=dcfg["voxel_size"], max_pillars=dcfg["max_pillars"], max_points_per_pillar=dcfg["max_points_per_pillar"], image_size=img_hw, augment=False, seed=args.seed, max_samples=max_s, depth_stride=d_stride)
    if args.eval_stride > 1 and not args.smoke_test:
        val_ds = torch.utils.data.Subset(val_ds, list(range(0, len(val_ds), args.eval_stride)))
    nw = 0 if args.smoke_test else args.num_workers
    tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, collate_fn=kradar_collate_fn, pin_memory=(dev.type=="cuda"), persistent_workers=(nw>0))
    vl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, collate_fn=kradar_collate_fn, pin_memory=(dev.type=="cuda"), persistent_workers=(nw>0))

    ref = UGVernierRefinerV2(
        img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
        bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
        in_point_ch=in_ch, num_classes=len(classes), pc_range=pc, img_hw=img_hw, depth_max_m=pc[3], dropout=0.20,
        xy_max_per_cls=(0.45, 0.65), lw_max_per_cls=(0.20, 0.25), yaw_max_per_cls=(0.18, 0.20), h_max_per_cls=(0.30, 0.45),
    ).to(dev)
    ema = SimpleModelEMA(ref, decay=args.ema_decay)
    opt = torch.optim.AdamW(ref.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(tl)*args.epochs), eta_min=args.lr*0.05)
    exp_dir = args.out_dir / args.exp_name; exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START KR UG-Vernier v2] {args.exp_name} | split={args.train_split}->{args.val_split} (val={len(val_ds)}) | params={sum(p.numel() for p in ref.parameters())/1e6:.3f}M", flush=True)

    if not args.smoke_test and not args.skip_ep0:
        ev0 = eval_kr(s1, ref, vl, dev, use_bf16, classes, rescore_betas=(0.0,))
        print(f"  [EP 000 PARITY] {ev0['sweep']}", flush=True)

    best_score, rng = -1.0, np.random.default_rng(args.seed)
    epochs = 1 if args.smoke_test else args.epochs
    for ep in range(1, epochs + 1):
        t0 = time.time(); ref.train(); sums = {}; steps = 0
        for batch in tl:
            bd = move_batch_to_device(batch, dev)
            s1o = extract_stage1_features(s1, bd, use_bf16=use_bf16, score_thresh=0.04, topk=80, nms_iou_thresh=0.45, use_rotated_nms=False)
            rp, pm = unpack_pillar_points_to_raw(bd["pillar_points"], bd["pillar_num_pts"], max_pts=4096)
            tgt = build_kr_props_and_targets(s1o["decoded"], batch["gt_boxes"], batch["gt_labels"], dev, max_props=64, rng=rng)
            if not tgt["prop_valid"].any(): continue
            opt.zero_grad(set_to_none=True)
            out = ref(tgt["proposals"], tgt["prop_labels"], tgt["prop_scores"], tgt["prop_sigmas"], rp, pm, s1o["f_img"], s1o["q_cam"], s1o["pred_depth"], s1o["depth_logits"], s1o["f_bev"], bd["radar2image"])
            l1 = _kr_stage_loss(out["refined_boxes_1"], out["dz_logits_1"], out["iou_logit_1"], tgt["proposals"], tgt["matched_gt"], tgt["pos_mask"], tgt["neg_mask"], ref.dz_grid_coarse, 0.25)
            l2 = _kr_stage_loss(out["refined_boxes"], out["dz_logits_2"], out["iou_logit"], out["refined_boxes_1"].detach(), tgt["matched_gt"], tgt["pos_mask"], tgt["neg_mask"], ref.dz_grid_fine, 0.12)
            loss = 0.65 * l1["loss"] + l2["loss"]
            loss.backward(); torch.nn.utils.clip_grad_norm_(ref.parameters(), 5.0); opt.step(); sched.step(); ema.update(ref)
            for k, v in [("loss", loss), ("z2", l2["loss_z"]), ("xy2", l2["loss_xy"]), ("ziou2", l2["loss_ziou"])]:
                sums[k] = sums.get(k, 0.0) + float(v.detach().cpu())
            steps += 1
            if args.smoke_test:
                print(f"[SMOKE KR V2 OK] loss={loss.item():.4f} | g_p1={ref.pass1.dz_score_head.weight.grad.norm().item():.4f} | g_p2={ref.pass2.dz_score_head.weight.grad.norm().item():.4f}", flush=True)
                return
        la = {k: round(v/max(steps,1), 4) for k, v in sums.items()}
        msg = f"[EP {ep:03d}/{epochs:03d}] {time.time()-t0:.1f}s | {la}"
        if ep % args.eval_interval == 0 or ep == epochs:
            ev = eval_kr(s1, ema.ema, vl, dev, use_bf16, classes)
            m03 = ev["best_eval"]["metrics"]["AP_3D@0.3"]
            m05 = ev["best_eval"]["metrics"]["AP_3D@0.5"]
            sc = float(m03["Sedan"]["total"])
            msg += f" | beta={ev['best_beta']:.2f} Sedan03={sc:.2f} Bus03={m03['Bus or Truck']['total']:.2f} mAP2_03={m03['mAP_2cls']:.2f} | Sedan05={m05['Sedan']['total']:.2f} mAP2_05={m05['mAP_2cls']:.2f}"
            atomic_save_json(ev, exp_dir / f"eval_epoch_{ep:03d}.json")
            if sc > best_score:
                best_score = sc
                atomic_save_json(ev, exp_dir / "best_eval.json")
                atomic_torch_save({"refiner_v2_state": {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}, "stage1_ckpt": str(args.stage1_ckpt), "best_beta": ev["best_beta"], "epoch": ep, "cfg": cfg}, exp_dir / "best_refiner.pt")
        print(msg, flush=True)


if __name__ == "__main__":
    main()
