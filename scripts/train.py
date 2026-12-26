#!/usr/bin/env python3
"""Unified Multi-GPU DDP / Single-GPU / 0-GPU CPU Dry-Run Trainer for ConfRad4D.

Engineering invariants:
- Automatic GPU detection + TF32 + cudnn.benchmark + native bf16 AMP (fp32 guard inside grid_sample).
- AdamW(fused=True on CUDA) + sqrt batch LR scaling + 5% Warmup + Cosine Annealing.
- 2-step VRAM dry-run probe on CUDA before epoch 1 (logs peak_vram_mib).
- Full trainable + buffer state_dict saved atomically (.tmp -> os.replace) -> exact 0.0 reload drift.
- Full --resume support + per-epoch CSV curves + lightweight .npz matched prediction cache export.
- Strict date-integer seed enforcement (seed 42 rejected!).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.kradar_dataset import KRadarSlimDataset, kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.kradar_eval import evaluate_kradar_predictions, extract_matched_pairs_for_conformal
from src.evaluation.vod_eval import evaluate_vod_predictions
from src.models.confrad4d import SUPPORTED_ARCHITECTURES, build_model
from src.models.heads import decode_center_predictions


def seed_everything(seed: int) -> None:
    if seed == 42:
        raise ValueError("Template seed 42 is forbidden; use YYYYMMDD integer seed (e.g. 20261215).")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def capture_full_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Capture complete model state_dict on CPU (parameters + BN buffers) -> guaranteed 0.0 reload drift."""
    raw = model.module if isinstance(model, DDP) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


class SimpleModelEMA:
    """Safe Exponential Moving Average wrapper (zero non-leaf refs, supports BN buffers)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.992) -> None:
        raw = model.module if isinstance(model, DDP) else model
        self.ema = copy.deepcopy(raw).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        raw = model.module if isinstance(model, DDP) else model
        msd = raw.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k].detach().to(v.device))


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=(device.type == "cuda"))
        elif k in ("gt_boxes", "gt_labels"):
            out[k] = [t.to(device, non_blocking=(device.type == "cuda")) for t in v]
        else:
            out[k] = v
    return out


def build_optimizer_param_groups(
    model: torch.nn.Module,
    base_lr: float,
    weight_decay: float,
    backbone_lr_mult: float = 0.2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate pretrained camera backbone (lower LR) from randomly initialized modules (full LR),
    and exclude bias/norm params from weight decay. Returns (param_groups, audit_summary).
    """
    raw = model.module if isinstance(model, DDP) else model
    buckets: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        is_cam_backbone = name.startswith("camera_branch.encoder.")
        lr = base_lr * backbone_lr_mult if is_cam_backbone else base_lr
        is_no_decay = (
            p.ndim < 2
            or name.endswith(".bias")
            or ".bn" in name
            or ".norm" in name
            or "raw_sigma0" in name
            or "raw_alpha_r" in name
            or "raw_beta" in name
            or "lambda_res" in name
            or "eta_prec" in name
            or name.endswith(".gamma")
        )
        wd = 0.0 if is_no_decay else weight_decay
        group_label = "cam_backbone" if is_cam_backbone else "new_modules"
        key = (f"{group_label}_{'no_wd' if is_no_decay else 'wd'}", lr, wd)
        buckets.setdefault(key, []).append(p)

    groups = []
    audit = []
    for (label, lr, wd), params in sorted(buckets.items()):
        groups.append({"params": params, "lr": lr, "weight_decay": wd, "group_name": label})
        audit.append(
            {
                "group": label,
                "n_tensors": len(params),
                "params_m": round(sum(p.numel() for p in params) / 1e6, 4),
                "lr": lr,
                "weight_decay": wd,
            }
        )
    return groups, audit


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    pc_range: tuple[float, ...],
    class_names: list[str],
    use_bf16: bool,
    score_thresh: float = 0.05,
    topk: int = 150,
    nms_iou_thresh: float = 0.40,
    iou_score_alpha: float = 0.40,
    max_batches: int | None = None,
    extract_matched: bool = True,
    dataset_kind: str = "kradar",
    use_rotated_nms: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None, float]:
    model.eval()
    raw_model = model.module if isinstance(model, DDP) else model
    frame_records = []
    val_losses = []

    for bi, batch in enumerate(val_loader):
        batch_dev = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = raw_model(batch_dev, compute_loss=True)
        val_losses.append(float(outputs["loss"].detach().cpu()))

        decoded = decode_center_predictions(
            outputs,
            pc_range=pc_range,
            score_thresh=score_thresh,
            topk=topk,
            nms_iou_thresh=nms_iou_thresh,
            iou_score_alpha=iou_score_alpha,
            use_rotated_nms=use_rotated_nms,
        )
        g_r_batch = outputs["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy()

        for i, dec in enumerate(decoded):
            frame_records.append(
                {
                    "gt_boxes": batch["gt_boxes"][i].numpy(),
                    "gt_labels": batch["gt_labels"][i].numpy(),
                    "pred_boxes": dec["boxes"],
                    "pred_labels": dec["labels"],
                    "pred_scores": dec["scores"],
                    "pred_sigmas": dec["sigmas"],
                    "g_r_mean": float(g_r_batch[i]),
                    "meta": batch["meta"][i],
                }
            )
        if max_batches is not None and (bi + 1) >= max_batches:
            break

    if dataset_kind == "vod":
        eval_report = evaluate_vod_predictions(frame_records, class_names=tuple(class_names))
        matched_npz = extract_matched_pairs_for_conformal(frame_records, match_iou_thr=0.25) if extract_matched else None
    else:
        eval_report = evaluate_kradar_predictions(frame_records, class_names=class_names, iou_thresholds=(0.3, 0.5))
        matched_npz = extract_matched_pairs_for_conformal(frame_records, match_iou_thr=0.3) if extract_matched else None
    mean_val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
    return eval_report, matched_npz, mean_val_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="ConfRad4D Unified DDP / 0-GPU Dry-Run Trainer")
    parser.add_argument("--config", type=Path, default=Path("configs/kradar_confrad4d.yaml"))
    parser.add_argument("--arch", type=str, default="confrad4d", choices=list(SUPPORTED_ARCHITECTURES))
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--train-split", type=str, default=None)
    parser.add_argument("--val-split", type=str, default=None)
    parser.add_argument("--select-metric", type=str, default="auto", choices=["auto", "sedan_ap3d_03", "map2_ap3d_03", "vod_eaa_map3d"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Override base LR (at eff_batch=32 ref)")
    parser.add_argument("--wd", type=float, default=None, help="Override weight decay")
    parser.add_argument("--backbone-lr-mult", type=float, default=None, help="Multiplier for pretrained camera backbone LR")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="If >0, track ModelEMA (e.g. 0.992) and eval EMA")
    parser.add_argument("--bev-stride", type=int, default=None, choices=[1, 2])
    parser.add_argument("--use-dist-depth", action="store_true", help="Enable LSS-style D-bin categorical depth distribution")
    parser.add_argument("--use-prob-depth-lift", action="store_true", help="Lift camera BEV using exact P(d=d_anchor|u,v) instead of E[d]")
    parser.add_argument("--use-height-concat", action="store_true", help="Height-preserving vertical slice fusion in RGC-Fusion")
    parser.add_argument("--use-cm-offset", action="store_true", help="Cross-modal offset_head([f_r, f_c_nom]) that sees actual extrinsic drift")
    parser.add_argument("--use-so3-calib", action="store_true", help="Enable 3-DOF SO(3) radar-camera correlation self-calibrator")
    parser.add_argument("--so3-mode", type=str, default="v1", choices=["v1", "factorized", "factorized_v2"], help="SO(3) calibrator architecture")
    parser.add_argument("--use-raw-blackout-guard", action="store_true", help="Pre-BN raw image_01 blackout guard (exact 0 deg & g_c=0)")
    parser.add_argument("--cam-blackout-prob", type=float, default=None, help="Explicit training probability of 100% camera blackout (for co-training raw_blackout_guard)")
    parser.add_argument("--use-spatial-patch-gate", action="store_true", help="Local 7x7 image luminance/variance spatial patch-reliability gate")
    parser.add_argument("--roll-jitter-ratio", type=float, default=None, help="Training roll jitter ratio relative to ext_jitter_deg (default 0.5; use 1.0 for full +-3 deg)")
    parser.add_argument("--no-spherical-physics", action="store_true", help="PRUGE ablation: disable spherical physics encoding")
    parser.add_argument("--no-inv-var-pool", action="store_true", help="PRUGE ablation: disable inverse-variance pillar pooling")
    parser.add_argument("--no-pillar-z-stats", action="store_true", help="PRUGE ablation: disable pillar elevation z-stats")
    parser.add_argument("--lambda-so3", type=float, default=1.0, help="Self-supervised SO(3) extrinsic drift loss weight")
    parser.add_argument("--use-fixed-gate-with-res", action="store_true", help="Pure single-factor gate ablation (retains res_fuse, fixes g=0.5)")
    parser.add_argument("--local-offset-max-px", type=float, default=None, help="Max bounded camera sampling offset in px (e.g. 40.0 for +-3.5 deg)")
    parser.add_argument("--ext-jitter-deg", type=float, default=None, help="Override training extrinsic jitter deg")
    parser.add_argument("--use-pillar-z-stats", action="store_true", help="Add explicit [z_mean,z_min,z_max,z_span] pillar channels in PRUGE")
    parser.add_argument("--use-ug-splat", action="store_true", help="Enable Uncertainty-Guided 3D Gaussian Radar-BEV Splatting (UG-Splat)")
    parser.add_argument("--ug-z-bands", type=int, default=6, help="Number of continuous z elevation bands in UG-Splat")
    parser.add_argument("--use-separate-head", action="store_true", help="Per-class SeparateCenterHead with physical dim/z priors")
    parser.add_argument("--use-aux-2d-seg", action="store_true", help="Training-only 2D projected foreground mask supervision (0 ms inference)")
    parser.add_argument("--lambda-aux-2d", type=float, default=0.50, help="Weight for training-only 2D aux foreground loss")
    parser.add_argument("--use-tight-radius", action="store_true", help="CenterPoint Gaussian target radius")
    parser.add_argument("--hm-min-overlap", type=float, default=None, help="CenterPoint Gaussian min_overlap (default 0.7; use 0.1-0.25 for physical BEV radius)")
    parser.add_argument("--hm-max-radius", type=int, default=None, help="Max Gaussian radius in BEV cells (default 6; scale to 8-10 for bev_stride=1)")
    parser.add_argument("--use-rotated-nms", action="store_true", help="Exact Shapely rotated BEV IoU in NMS")
    parser.add_argument("--bev-dropout", type=float, default=0.0, help="Spatial Dropout2d in BEV neck (anti-overfit)")
    parser.add_argument("--head-dropout", type=float, default=0.0, help="Spatial Dropout2d in SeparateCenterHead")
    parser.add_argument("--drop-path", type=float, default=0.0, help="Stochastic depth drop_path_rate for ConvNeXt/Swin")
    parser.add_argument("--img-h", type=int, default=None, help="Override image height (divisible by 32)")
    parser.add_argument("--img-w", type=int, default=None, help="Override image width (divisible by 32)")
    parser.add_argument("--depth-bins", type=int, default=48)
    parser.add_argument("--use-p2-fpn", action="store_true", help="Enable 1/4-stride P2 FPN visual features")
    parser.add_argument("--height-anchors", type=int, default=None)
    parser.add_argument("--xy-overshoot", type=float, default=None)
    parser.add_argument("--z-boost", type=float, default=None)
    parser.add_argument("--dim-boost", type=float, default=None)
    parser.add_argument("--z-min", type=float, default=None, help="Override pc_range z_min")
    parser.add_argument("--z-max", type=float, default=None, help="Override pc_range z_max")
    parser.add_argument("--pitch-jitter-deg", type=float, default=0.0, help="Exact projection-invariant bridge/slope pitch aug (VoD)")
    parser.add_argument("--z-shift-m", type=float, default=0.0, help="Exact projection-invariant vertical z-shift aug (VoD)")
    parser.add_argument("--gate-clean-floor", type=float, default=None)
    parser.add_argument("--cam-deg-prob", type=float, default=None)
    parser.add_argument("--eval-score-thresh", type=float, default=0.05)
    parser.add_argument("--eval-topk", type=int, default=150)
    parser.add_argument("--eval-nms", type=float, default=0.40)
    parser.add_argument("--eval-iou-alpha", type=float, default=0.40)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-local-offset", action="store_true")
    parser.add_argument("--no-inv-var-gate", action="store_true")
    parser.add_argument("--use-het-head", action="store_true")
    parser.add_argument("--no-het-head", action="store_true")
    parser.add_argument("--detach-sigma", action="store_true")
    parser.add_argument("--allow-test-val", action="store_true", help="Explicit ack when evaluating on official test split")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-interval", type=int, default=2)
    parser.add_argument("--cpu-dry-run", action="store_true", help="Strict 0-GPU CPU end-to-end verification mode")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--eval-stride", type=int, default=1, help="Subsample val set by stride for fast probe monitoring (>1)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    seed_everything(seed)

    dataset_kind = "vod" if "vod" in str(cfg.get("dataset_name", "")).lower() or "delft" in str(cfg.get("dataset_name", "")).lower() else "kradar"
    if args.train_split is None:
        args.train_split = "train" if dataset_kind == "vod" else "seq_train"
    if args.val_split is None:
        args.val_split = "val" if dataset_kind == "vod" else "seq_cal"
    if args.select_metric == "auto":
        args.select_metric = "vod_eaa_map3d" if dataset_kind == "vod" else "sedan_ap3d_03"

    if args.val_split in ("test", "seq_test") and not args.allow_test_val and not args.cpu_dry_run:
        raise ValueError(
            f"--val-split={args.val_split} touches test split! "
            "Use --train-split seq_train --val-split seq_cal for leak-free model selection, "
            "or pass --allow-test-val explicitly for official RTNH/DPFT-parity reporting."
        )

    # Optional CLI ablation overrides
    if args.backbone:
        cfg["model"]["camera_encoder"]["backbone"] = args.backbone
    if args.no_pretrained:
        cfg["model"]["camera_encoder"]["pretrained"] = False
    if args.no_local_offset:
        cfg["model"]["fusion"]["use_local_offset"] = False
    if args.no_inv_var_gate:
        cfg["model"]["fusion"]["use_inverse_variance_gating"] = False
    if args.detach_sigma:
        cfg["model"]["head"]["detach_sigma_branch"] = True
    if args.use_het_head:
        cfg["model"]["head"]["use_het_head"] = True
    elif args.no_het_head:
        cfg["model"]["head"]["use_het_head"] = False
    if args.bev_stride is not None:
        cfg["model"]["radar_encoder"]["bev_stride"] = int(args.bev_stride)
    if args.use_dist_depth:
        cfg["model"]["camera_encoder"]["use_dist_depth"] = True
        cfg["model"]["camera_encoder"]["depth_bins"] = int(args.depth_bins)
    if args.use_prob_depth_lift:
        cfg["model"]["camera_encoder"]["use_dist_depth"] = True
        cfg["model"]["fusion"]["use_prob_depth_lift"] = True
    if args.use_height_concat:
        cfg["model"]["fusion"]["use_height_concat"] = True
    if args.use_cm_offset:
        cfg["model"]["fusion"]["use_cm_offset"] = True
    if args.use_so3_calib:
        cfg["model"]["fusion"]["use_so3_calib"] = True
        cfg["model"]["fusion"]["so3_mode"] = str(args.so3_mode)
        cfg.setdefault("loss", {})["lambda_so3"] = float(args.lambda_so3)
    if args.use_fixed_gate_with_res:
        cfg["model"]["fusion"]["use_inverse_variance_gating"] = False
        cfg["model"]["fusion"]["use_fixed_gate_with_res"] = True
    if args.local_offset_max_px is not None:
        cfg["model"]["fusion"]["local_offset_max_px"] = float(args.local_offset_max_px)
    if args.ext_jitter_deg is not None:
        cfg["data"]["augmentation"]["extrinsic_jitter_deg"] = float(args.ext_jitter_deg)
    if args.use_pillar_z_stats:
        cfg["model"]["radar_encoder"]["use_pillar_z_stats"] = True
    if args.use_ug_splat:
        cfg["model"]["radar_encoder"]["use_ug_splat"] = True
        cfg["model"]["radar_encoder"]["ug_z_bands"] = int(args.ug_z_bands)
    if args.use_separate_head:
        cfg["model"]["head"]["use_separate_head"] = True
    if args.use_aux_2d_seg:
        cfg["model"]["camera_encoder"]["use_aux_2d_seg"] = True
        cfg.setdefault("loss", {})["lambda_aux_2d"] = float(args.lambda_aux_2d)
    if args.use_tight_radius:
        cfg.setdefault("loss", {})["use_tight_radius"] = True
    if args.hm_min_overlap is not None:
        cfg.setdefault("loss", {})["hm_min_overlap"] = float(args.hm_min_overlap)
    if args.hm_max_radius is not None:
        cfg.setdefault("loss", {})["hm_max_radius"] = int(args.hm_max_radius)
    if args.bev_dropout > 0.0:
        cfg["model"]["bev_dropout"] = float(args.bev_dropout)
    if args.head_dropout > 0.0:
        cfg["model"]["head"]["head_dropout"] = float(args.head_dropout)
    if args.drop_path > 0.0:
        cfg["model"]["camera_encoder"]["drop_path_rate"] = float(args.drop_path)
    if args.img_h is not None and args.img_w is not None:
        cfg["data"]["image_size"] = [int(args.img_h), int(args.img_w)]
    if args.use_p2_fpn:
        cfg["model"]["camera_encoder"]["use_p2_fpn"] = True
    if args.height_anchors is not None:
        cfg["model"]["fusion"]["height_anchors"] = int(args.height_anchors)
    if args.xy_overshoot is not None:
        cfg["model"]["head"]["xy_overshoot"] = float(args.xy_overshoot)
    if args.z_boost is not None:
        cfg.setdefault("loss", {})["z_boost"] = float(args.z_boost)
    if args.dim_boost is not None:
        cfg.setdefault("loss", {})["dim_boost"] = float(args.dim_boost)
    if args.z_min is not None:
        cfg["data"]["point_cloud_range"][2] = float(args.z_min)
        cfg["data"]["voxel_size"][2] = float(cfg["data"]["point_cloud_range"][5] - cfg["data"]["point_cloud_range"][2])
    if args.z_max is not None:
        cfg["data"]["point_cloud_range"][5] = float(args.z_max)
        cfg["data"]["voxel_size"][2] = float(cfg["data"]["point_cloud_range"][5] - cfg["data"]["point_cloud_range"][2])
    if args.gate_clean_floor is not None:
        cfg.setdefault("loss", {})["gate_clean_floor"] = float(args.gate_clean_floor)
    if args.cam_deg_prob is not None:
        cfg["data"]["augmentation"]["camera_degradation_prob"] = float(args.cam_deg_prob)
    if args.cam_blackout_prob is not None:
        cfg["data"]["augmentation"]["camera_blackout_prob"] = float(args.cam_blackout_prob)
    if args.wd is not None:
        cfg["training"]["optimizer"]["weight_decay"] = float(args.wd)
    if args.use_raw_blackout_guard:
        cfg["model"]["fusion"]["use_raw_blackout_guard"] = True
    if args.use_spatial_patch_gate:
        cfg["model"]["fusion"]["use_spatial_patch_gate"] = True
    if args.no_spherical_physics:
        cfg["model"]["radar_encoder"]["use_spherical_physics"] = False
    if args.no_inv_var_pool:
        cfg["model"]["radar_encoder"]["use_inverse_variance_pooling"] = False
    if args.no_pillar_z_stats:
        cfg["model"]["radar_encoder"]["use_pillar_z_stats"] = False
    # Persist aug args inside cfg so run_config.json never silently omits CLI-only flags
    cfg.setdefault("data", {}).setdefault("augmentation", {})["pitch_jitter_deg"] = float(args.pitch_jitter_deg)
    cfg["data"]["augmentation"]["z_shift_m"] = float(args.z_shift_m)
    if args.roll_jitter_ratio is not None:
        cfg["data"]["augmentation"]["roll_jitter_ratio"] = float(args.roll_jitter_ratio)
    roll_ratio = float(cfg["data"]["augmentation"].get("roll_jitter_ratio", 0.5))

    # Setup device / DDP
    if args.cpu_dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
        is_ddp = False
        rank, world_size = 0, 1
        use_bf16 = False
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        is_ddp = world_size > 1
        if is_ddp:
            dist.init_process_group(backend="nccl")
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg["training"].get("tf32", True))
            torch.backends.cudnn.allow_tf32 = bool(cfg["training"].get("tf32", True))
            torch.backends.cudnn.benchmark = True
            use_bf16 = torch.cuda.is_bf16_supported() and cfg["training"].get("amp_dtype", "bfloat16") == "bfloat16"
        else:
            use_bf16 = False

    is_main = rank == 0
    exp_dir = args.out_dir / args.exp_name
    if is_main:
        exp_dir.mkdir(parents=True, exist_ok=True)

    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else cfg["training"]["batch_size_per_gpu"])
    num_workers = int(args.num_workers if args.num_workers is not None else cfg["training"]["num_workers"])
    if args.cpu_dry_run:
        batch_size = min(batch_size, 2)
        num_workers = 0

    max_samples = (batch_size * (args.max_train_batches or 2)) if args.cpu_dry_run else None
    val_max_samples = (batch_size * (args.max_val_batches or 2)) if args.cpu_dry_run else None
    d_stride = 4 if bool(cfg["model"]["camera_encoder"].get("use_p2_fpn", False)) else 8
    use_aux_2d = bool(cfg["model"]["camera_encoder"].get("use_aux_2d_seg", False))
    if dataset_kind == "vod":
        in_ch = int(dcfg.get("in_point_ch", 7))
        train_ds = VoDDataset(
            root=root,
            split=args.train_split,
            pc_range=dcfg["point_cloud_range"],
            voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"],
            max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]),
            in_point_ch=in_ch,
            augment=True,
            extrinsic_jitter_deg=dcfg["augmentation"]["extrinsic_jitter_deg"],
            camera_degradation_prob=dcfg["augmentation"]["camera_degradation_prob"],
            seed=seed,
            max_samples=max_samples,
            depth_stride=d_stride,
            aux_2d_fg=use_aux_2d,
            pitch_jitter_deg=args.pitch_jitter_deg,
            z_shift_m=args.z_shift_m,
            roll_jitter_ratio=roll_ratio,
            camera_blackout_prob=float(dcfg["augmentation"].get("camera_blackout_prob", 0.0)),
        )
        val_ds = VoDDataset(
            root=root,
            split=args.val_split,
            pc_range=dcfg["point_cloud_range"],
            voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"],
            max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]),
            in_point_ch=in_ch,
            augment=False,
            seed=seed,
            max_samples=val_max_samples,
            depth_stride=d_stride,
            aux_2d_fg=False,
        )
        if args.eval_stride > 1 and not args.cpu_dry_run:
            val_ds.frame_ids = val_ds.frame_ids[:: int(args.eval_stride)]
    else:
        train_ds = KRadarSlimDataset(
            root=root,
            split=args.train_split,
            pc_range=dcfg["point_cloud_range"],
            voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"],
            max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]),
            augment=True,
            extrinsic_jitter_deg=dcfg["augmentation"]["extrinsic_jitter_deg"],
            camera_degradation_prob=dcfg["augmentation"]["camera_degradation_prob"],
            data_fraction=args.data_fraction,
            seed=seed,
            max_samples=max_samples,
            depth_stride=d_stride,
            aux_2d_fg=use_aux_2d,
            roll_jitter_ratio=roll_ratio,
        )
        val_ds = KRadarSlimDataset(
            root=root,
            split=args.val_split,
            pc_range=dcfg["point_cloud_range"],
            voxel_size=dcfg["voxel_size"],
            max_pillars=dcfg["max_pillars"],
            max_points_per_pillar=dcfg["max_points_per_pillar"],
            image_size=tuple(dcfg["image_size"]),
            augment=False,
            seed=seed,
            max_samples=val_max_samples,
            depth_stride=d_stride,
            aux_2d_fg=False,
        )
        if args.eval_stride > 1 and not args.cpu_dry_run:
            val_ds.records = val_ds.records[:: int(args.eval_stride)]

    eval_batch_size = int(args.eval_batch_size if args.eval_batch_size is not None else (batch_size if args.cpu_dry_run else max(batch_size, batch_size * 2)))
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=kradar_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=(not args.cpu_dry_run),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=kradar_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model = build_model(cfg, arch=args.arch).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    if is_ddp:
        # Non-confrad4d architectures leave auxiliary heads (dummy_rel_head / q_cam) unattached to loss
        model = DDP(model, device_ids=[device.index], find_unused_parameters=(args.arch != "confrad4d"))

    # Square-root batch LR scaling anchored to B_ref = 32 + differential backbone LR
    eff_batch = batch_size * world_size
    lr_ref = float(args.lr if args.lr is not None else cfg["training"]["optimizer"].get("lr_ref_b32", 8e-4))
    scaled_lr = lr_ref * math.sqrt(eff_batch / 32.0)
    bb_name = str(cfg["model"]["camera_encoder"].get("backbone", "resnet34")).lower()
    default_bb_mult = 0.15 if "convnext" in bb_name else 0.25
    bb_lr_mult = float(args.backbone_lr_mult if args.backbone_lr_mult is not None else cfg["training"]["optimizer"].get("backbone_lr_mult", default_bb_mult))
    wd = float(cfg["training"]["optimizer"].get("weight_decay", 0.01))
    # PyTorch 2.4 _fused_adamw_ can crash on timm ConvNeXt parameter/grad layouts; use foreach=True safely
    use_fused = (
        (device.type == "cuda")
        and bool(cfg["training"]["optimizer"].get("fused", True))
        and ("convnext" not in bb_name)
    )

    param_groups, param_group_audit = build_optimizer_param_groups(
        model, base_lr=scaled_lr, weight_decay=wd, backbone_lr_mult=bb_lr_mult
    )
    optimizer = torch.optim.AdamW(param_groups, lr=scaled_lr, weight_decay=wd, fused=use_fused, foreach=(not use_fused and device.type == "cuda"))
    ema_helper = SimpleModelEMA(model, decay=args.ema_decay) if (args.ema_decay > 0.0 and is_main) else None

    steps_per_epoch = max(1, min(len(train_loader), args.max_train_batches) if args.max_train_batches else len(train_loader))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_steps * float(cfg["training"]["scheduler"].get("warmup_ratio", 0.05))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    best_metric = -1.0
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw = model.module if isinstance(model, DDP) else model
        raw.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        if is_main:
            print(f"[RESUME] Loaded {args.resume} at epoch {start_epoch}, best_metric={best_metric:.3f}", flush=True)

    # 2-Step Memory Probe (CUDA only) before formal training loop
    peak_vram_mib = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        probe_iter = iter(train_loader)
        for _ in range(min(2, len(train_loader))):
            b_probe = move_batch_to_device(next(probe_iter), device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out_p = model(b_probe, compute_loss=True)
            out_p["loss"].backward()
            optimizer.zero_grad(set_to_none=True)
        peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2)

    if is_main:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU_DRY_RUN"
        run_cfg = {
            "exp_name": args.exp_name,
            "arch": args.arch,
            "train_split": args.train_split,
            "val_split": args.val_split,
            "select_metric": args.select_metric,
            "eval_stride": args.eval_stride,
            "seed": seed,
            "device": str(device),
            "gpu_name": gpu_name,
            "world_size": world_size,
            "batch_size_per_gpu": batch_size,
            "eval_batch_size": eval_batch_size,
            "effective_batch_size": eff_batch,
            "scaled_lr": scaled_lr,
            "backbone_lr_mult": bb_lr_mult,
            "param_groups": param_group_audit,
            "use_bf16": use_bf16,
            "ema_decay": float(args.ema_decay),
            "use_rotated_nms": bool(args.use_rotated_nms),
            "pitch_jitter_deg": float(args.pitch_jitter_deg),
            "z_shift_m": float(args.z_shift_m),
            "cli_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "params_m": round(n_params_m, 3),
            "peak_vram_mib_probe": round(peak_vram_mib, 1),
            "train_frames": len(train_ds),
            "val_frames": len(val_ds),
            "cfg": cfg,
        }
        atomic_save_json(run_cfg, exp_dir / "run_config.json")
        print(
            f"[START] {args.exp_name} | arch={args.arch} | split={args.train_split}->{args.val_split} "
            f"| select={args.select_metric} | params={n_params_m:.2f}M | "
            f"device={gpu_name}x{world_size} | B_eff={eff_batch} | lr={scaled_lr:.5f} (bb_mult={bb_lr_mult}) | "
            f"bf16={use_bf16} | probe_vram={peak_vram_mib:.0f} MiB",
            flush=True,
        )
        for pg in param_group_audit:
            print(
                f"  [PARAM_GROUP] {pg['group']:20s} | params={pg['params_m']:7.3f}M | lr={pg['lr']:.6e} | wd={pg['weight_decay']}",
                flush=True,
            )

    curves_csv = exp_dir / "training_curves.csv"
    if is_main and not curves_csv.exists():
        with curves_csv.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "sedan_ap3d_03", "map2_ap3d_03", "lr", "epoch_sec"])

    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        t_ep = time.time()
        loss_accum = []
        comp_accum: dict[str, list[float]] = {k: [] for k in ("loss_hm", "loss_reg", "loss_iou", "loss_het", "loss_depth", "loss_gate", "loss_aux_2d")}

        for bi, batch in enumerate(train_loader):
            batch_dev = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch_dev, compute_loss=True)
                loss = outputs["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={bi}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            if ema_helper is not None:
                ema_helper.update(model)
            scheduler.step()
            loss_accum.append(float(loss.detach().cpu()))
            for ck in comp_accum:
                if ck in outputs:
                    comp_accum[ck].append(float(outputs[ck].detach().cpu()))

            if args.max_train_batches and (bi + 1) >= args.max_train_batches:
                break

        mean_train_loss = float(np.mean(loss_accum))
        comp_str = " ".join(f"{ck[5:]}={float(np.mean(v)):.3f}" for ck, v in comp_accum.items() if v)
        ep_sec = time.time() - t_ep

        if is_main:
            val_loss = float("nan")
            sedan_ap = float("nan")
            map2_ap = float("nan")

            do_eval = ((epoch + 1) % args.eval_interval == 0) or (epoch + 1 == epochs)
            if do_eval:
                t_ev = time.time()
                eval_model = ema_helper.ema if ema_helper is not None else model
                eval_rep, matched_npz, val_loss = run_validation(
                    eval_model,
                    val_loader,
                    device,
                    pc_range=tuple(dcfg["point_cloud_range"]),
                    class_names=list(dcfg["classes"]),
                    use_bf16=use_bf16,
                    score_thresh=args.eval_score_thresh,
                    topk=args.eval_topk,
                    nms_iou_thresh=args.eval_nms,
                    iou_score_alpha=args.eval_iou_alpha,
                    max_batches=args.max_val_batches,
                    extract_matched=True,
                    dataset_kind=dataset_kind,
                    use_rotated_nms=args.use_rotated_nms,
                )
                ev_sec = time.time() - t_ev
                if dataset_kind == "vod":
                    eaa = eval_rep["regions"]["EAA"]
                    dc = eval_rep["regions"]["DC"]
                    sedan_ap = float(eaa["mAP_3D"])
                    map2_ap = float(dc["mAP_3D"])
                    sel_val = sedan_ap
                    eval_line = (
                        f"  [EVAL VoD {args.val_split}] ep={epoch+1:03d} | {ev_sec:.1f}s | "
                        f"EAA_3D={sedan_ap:.2f} (Car={eaa['Car']['AP_3D']:.2f} Ped={eaa['Pedestrian']['AP_3D']:.2f} Cyc={eaa['Cyclist']['AP_3D']:.2f}) | "
                        f"DC_3D={map2_ap:.2f} | EAA_BEV={eaa['mAP_BEV']:.2f}"
                    )
                else:
                    ap3d_03 = eval_rep["metrics"]["AP_3D@0.3"]
                    sedan_ap = float(ap3d_03[dcfg["classes"][0]]["total"])
                    map2_ap = float(ap3d_03["mAP_2cls"])
                    sel_val = sedan_ap if args.select_metric == "sedan_ap3d_03" else map2_ap
                    eval_line = (
                        f"  [EVAL {args.val_split}] ep={epoch+1:03d} | {ev_sec:.1f}s | "
                        f"Sedan@0.3={sedan_ap:.2f} | mAP2@0.3={map2_ap:.2f} | "
                        f"Sedan@0.5={eval_rep['metrics']['AP_3D@0.5'][dcfg['classes'][0]]['total']:.2f} | "
                        f"g_r={ {k: v['g_r_mean'] for k, v in eval_rep.get('weather_gating', {}).items()} }"
                    )
                eval_rep["eval_sec"] = round(ev_sec, 1)
                eval_rep["val_split"] = args.val_split
                eval_rep["eval_stride"] = args.eval_stride

                atomic_save_json(eval_rep, exp_dir / f"eval_epoch_{epoch+1:03d}.json")
                if sel_val >= best_metric:
                    best_metric = sel_val
                    atomic_torch_save(
                        {
                            "epoch": epoch,
                            "arch": args.arch,
                            "dataset_kind": dataset_kind,
                            "seed": seed,
                            "is_ema": ema_helper is not None,
                            "select_metric": args.select_metric,
                            "val_split": args.val_split,
                            "best_metric": best_metric,
                            "model_state": capture_full_state_dict(eval_model),
                            "cfg": cfg,
                        },
                        exp_dir / "best.pt",
                    )
                    if matched_npz is not None:
                        np.savez_compressed(exp_dir / "best_val_matched.npz", **matched_npz)
                    atomic_save_json(eval_rep, exp_dir / "best_eval.json")
                print(eval_line, flush=True)

            # Always save atomic resumable checkpoint
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "arch": args.arch,
                    "seed": seed,
                    "best_metric": best_metric,
                    "model_state": capture_full_state_dict(model),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "cfg": cfg,
                },
                exp_dir / "last.pt",
            )

            cur_lr = optimizer.param_groups[0]["lr"]
            with curves_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch + 1, round(mean_train_loss, 5), round(val_loss, 5) if not math.isnan(val_loss) else "", round(sedan_ap, 3) if not math.isnan(sedan_ap) else "", round(map2_ap, 3) if not math.isnan(map2_ap) else "", f"{cur_lr:.6e}", round(ep_sec, 1)])

            atomic_save_json(
                {
                    "exp_name": args.exp_name,
                    "arch": args.arch,
                    "epoch": epoch + 1,
                    "total_epochs": epochs,
                    "train_loss": round(mean_train_loss, 5),
                    "val_loss": None if math.isnan(val_loss) else round(val_loss, 5),
                    "sedan_ap3d_03": None if math.isnan(sedan_ap) else round(sedan_ap, 3),
                    "map2_ap3d_03": None if math.isnan(map2_ap) else round(map2_ap, 3),
                    "best_map2_ap3d_03": round(best_metric, 3),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                exp_dir / "heartbeat_status.json",
            )
            m_label = ("EAA_3D", "DC_3D") if dataset_kind == "vod" else ("Sedan_AP3D@0.3", "mAP2")
            print(
                f"[EP {epoch+1:03d}/{epochs:03d}] train_loss={mean_train_loss:.4f} ({comp_str}) | val_loss={val_loss:.4f} | "
                f"{m_label[0]}={sedan_ap:.2f} | {m_label[1]}={map2_ap:.2f} | best={best_metric:.2f} | {ep_sec:.1f}s",
                flush=True,
            )

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
