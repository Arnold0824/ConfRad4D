#!/usr/bin/env python3
"""CPU-only (0-GPU) Server Readiness Prep:
1. Build fast pre-parsed K-Radar Slim metadata index cache (kradar_slim_index.pkl).
2. Pre-cache timm pretrained backbones (resnet34, resnet18, convnext_tiny) into HF_HOME / TORCH_HOME.
3. Benchmark real multi-worker DataLoader throughput on K-Radar Slim (CPU-only).
4. Render 4-panel DataLoader batch projection check (2 clean + 2 horizontally flipped at 384x768)
   to visually verify exact radar2image updates after resize + bottom-crop + horizontal flip.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.kradar_dataset import KRadarSlimDataset, build_kradar_index, kradar_collate_fn


def _box_corners(box: np.ndarray) -> np.ndarray:
    cx, cy, cz, l, w, h, th = [float(v) for v in box]
    xs = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2])
    ys = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2])
    zs = np.array([-h / 2, -h / 2, -h / 2, -h / 2, h / 2, h / 2, h / 2, h / 2])
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (rot @ np.vstack([xs, ys, zs])).T + np.array([cx, cy, cz])


def _proj(pts: np.ndarray, r2i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hom = np.concatenate([pts[:, :3], np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    p = (r2i.astype(np.float64) @ hom.T).T
    d = p[:, 2]
    uv = p[:, :2] / np.maximum(d[:, None], 1e-6)
    return uv, d


def render_dataloader_batch_check(ds_clean: KRadarSlimDataset, ds_aug: KRadarSlimDataset, out_png: Path) -> None:
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    # Pick 2 frames with vehicles in Normal & Fog/Rain
    chosen = []
    for idx in range(0, len(ds_clean), max(1, len(ds_clean) // 80)):
        rec = ds_clean.records[idx]
        if len(rec["boxes"]) >= 2:
            w = ds_clean.seq_info[rec["seq"]]["weather"]
            if len(chosen) == 0 and w == "Normal":
                chosen.append(idx)
            elif len(chosen) == 1 and w in ("Fog", "Rain", "Heavysnow", "Sleet"):
                chosen.append(idx)
        if len(chosen) >= 2:
            break
    if len(chosen) < 2:
        chosen = [0, min(100, len(ds_clean) - 1)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 8.5), dpi=130)
    for row, idx in enumerate(chosen):
        sample_clean = ds_clean[idx]
        # Force an augmented sample where horizontal flip triggers so we explicitly check flip geometry!
        sample_aug = None
        for _ in range(20):
            cand = ds_aug[idx]
            if not np.allclose(cand["radar2image_clean"].numpy(), sample_clean["radar2image_clean"].numpy()):
                sample_aug = cand
                break
        if sample_aug is None:
            sample_aug = ds_aug[idx]

        for col, (tag, samp) in enumerate([("Clean 384x768 (resize+bottom-crop)", sample_clean), ("Aug 384x768 (sync H-Flip + jitter/deg)", sample_aug)]):
            ax = axes[row, col]
            img = (samp["image_01"].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
            h_i, w_i = img.shape[:2]
            r2i = samp["radar2image_clean"].numpy()
            ax.imshow(img)

            # Overlay valid sparse depth anchor cells (stride 8)
            dm = samp["depth_map"].numpy()[0]
            mk = samp["depth_mask"].numpy()[0] > 0.5
            vy, vx = np.where(mk)
            if len(vx) > 0:
                ax.scatter(vx * 8 + 4, vy * 8 + 4, c=dm[vy, vx], cmap="turbo", s=8, alpha=0.65, vmin=5, vmax=65)

            # Project transformed GT boxes through transformed radar2image_clean
            for box, cid in zip(samp["gt_boxes"].numpy(), samp["gt_labels"].numpy()):
                uv, d = _proj(_box_corners(box), r2i)
                if np.any(d <= 1.0):
                    continue
                color = "#00FF66" if cid == 0 else "#FF9900"
                for i0, i1 in edges:
                    ax.plot([uv[i0, 0], uv[i1, 0]], [uv[i0, 1], uv[i1, 1]], color=color, linewidth=1.8)

            ax.set_xlim(0, w_i)
            ax.set_ylim(h_i, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            m = samp["meta"]
            ax.set_title(
                f"{tag} | Seq {m['seq']} ({m['weather']}) | pillars={int(samp['num_valid_pillars'])} | depth_pts={int(mk.sum())} | deg={float(samp['cam_degraded']):.2f}",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle("ConfRad4D DataLoader Transform Verification (384x768 Resize+Crop, Sync H-Flip, & Radar Sparse Depth Anchors)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build K-Radar index, pre-cache backbones, and benchmark CPU DataLoader.")
    parser.add_argument("--config", type=Path, default=Path("configs/kradar_confrad4d.yaml"))
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--bench-batches", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(cfg["data"]["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    # 1. Build fast pre-parsed metadata index cache
    t0 = time.time()
    idx_path = root / "kradar_slim_index.pkl"
    index = build_kradar_index(root, idx_path)
    print(
        f"[1/4] Built {idx_path} ({idx_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.2f}s | "
        f"train={len(index['splits']['train'])}, test={len(index['splits']['test'])}, seqs={len(index['seq_info'])}",
        flush=True,
    )

    # 2. Pre-cache timm pretrained visual backbones (on CPU via HF_ENDPOINT mirror)
    if not args.skip_weights:
        for bb in ["resnet34", "resnet18", "convnext_tiny"]:
            t1 = time.time()
            out_idx = (1, 2, 3) if "convnext" in bb else (2, 3, 4)
            m = timm.create_model(bb, pretrained=True, features_only=True, out_indices=out_idx)
            n_params = sum(p.numel() for p in m.parameters()) / 1e6
            print(f"[2/4] Pre-cached timm backbone '{bb}' ({n_params:.2f}M params, chs={m.feature_info.channels()}) in {time.time()-t1:.1f}s", flush=True)
            del m

    # 3. Benchmark real multi-worker DataLoader on CPU
    dcfg = cfg["data"]
    t2 = time.time()
    ds_train = KRadarSlimDataset(
        root=root,
        split="train",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        augment=True,
        extrinsic_jitter_deg=dcfg["augmentation"]["extrinsic_jitter_deg"],
        camera_degradation_prob=dcfg["augmentation"]["camera_degradation_prob"],
    )
    print(f"[3/4] KRadarSlimDataset(train) initialized from index in {time.time()-t2:.3f}s (len={len(ds_train)})", flush=True)

    # Warm up Numba JIT on 1 sample before timing multi-worker loader
    _ = ds_train[0]

    loader = DataLoader(
        ds_train,
        batch_size=16,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=kradar_collate_fn,
        pin_memory=False,
        persistent_workers=False,
    )
    t3 = time.time()
    frames_seen = 0
    for bi, batch in enumerate(loader):
        frames_seen += batch["image"].shape[0]
        if bi == 0:
            print(
                f"      Sample batch shapes: image={tuple(batch['image'].shape)}, "
                f"pillars={tuple(batch['pillar_points'].shape)}, "
                f"depth={tuple(batch['depth_map'].shape)}, "
                f"valid_pillars_mean={batch['num_valid_pillars'].float().mean():.1f}, "
                f"depth_anchors_mean={batch['depth_mask'].sum(dim=(1,2,3)).mean():.1f}",
                flush=True,
            )
        if bi + 1 >= args.bench_batches:
            break
    dt = time.time() - t3
    print(
        f"[3/4] Real DataLoader CPU throughput ({args.num_workers} workers, B=16): "
        f"{frames_seen} frames in {dt:.2f}s -> {frames_seen/dt:.1f} frames/s ({dt/args.bench_batches*1000:.1f} ms/batch)",
        flush=True,
    )

    # 4. Render transformed batch visual verification grid
    ds_clean = KRadarSlimDataset(
        root=root,
        split="test",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        augment=False,
    )
    ds_aug_test = KRadarSlimDataset(
        root=root,
        split="test",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        augment=True,
        extrinsic_jitter_deg=0.0,
        camera_degradation_prob=0.0,
    )
    out_png = PROJECT_ROOT / "experiments" / "phase0_vis_check" / "dataloader_batch_projection_check.png"
    render_dataloader_batch_check(ds_clean, ds_aug_test, out_png)
    print(f"[4/4] Saved DataLoader projection sanity check -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
