#!/usr/bin/env python3
"""Export Official New VoD Leaderboard Flat-ZIP Submission (2,247 test frames).

Strictly verifies:
- Exact 2,247 frame IDs matching lidar/ImageSets/test.txt (0 missing, 0 extra).
- Flat archive root (0 subdirectories, 0 macOS metadata).
- Format: <Class> -1 -1 <alpha> <x1> <y1> <x2> <y2> <h> <w> <l> <x> <y> <z> <ry> <score>
- Mandatory final confidence score column (otherwise official scorer returns 0!).
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import move_batch_to_device
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.vod_eval import (
    VOD_CLASSES,
    evaluate_vod_predictions,
    radar_boxes_to_kitti_camera_lines,
    write_vod_submission_zip,
)
from src.models.confrad4d import build_model
from src.models.heads import _bev_box_iou_rotated, decode_center_predictions
from src.models.z_refiner import UGVernierRefiner
from src.models.z_refiner_v2 import UGVernierRefinerV2


def _merge_boxes_wbf(
    boxes_a: np.ndarray,
    scores_a: np.ndarray,
    labels_a: np.ndarray,
    sigmas_a: np.ndarray,
    boxes_b: np.ndarray,
    scores_b: np.ndarray,
    labels_b: np.ndarray,
    sigmas_b: np.ndarray,
    iou_thr: float = 0.50,
    score_mode: str = "mean2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Class-aware Weighted Boxes Fusion over original + H-flip TTA detections."""
    all_b = np.concatenate([boxes_a, boxes_b], axis=0) if (len(boxes_a) and len(boxes_b)) else (boxes_a if len(boxes_a) else boxes_b)
    all_s = np.concatenate([scores_a, scores_b], axis=0) if (len(scores_a) and len(scores_b)) else (scores_a if len(scores_a) else scores_b)
    all_l = np.concatenate([labels_a, labels_b], axis=0) if (len(labels_a) and len(labels_b)) else (labels_a if len(labels_a) else labels_b)
    all_g = np.concatenate([sigmas_a, sigmas_b], axis=0) if (len(sigmas_a) and len(sigmas_b)) else (sigmas_a if len(sigmas_a) else sigmas_b)
    if len(all_s) == 0:
        return all_b, all_s, all_l, all_g
    order = np.argsort(-all_s)
    clusters: list[list[int]] = []
    for idx in order:
        best_c = -1
        best_iou = iou_thr
        for ci, cl in enumerate(clusters):
            rep = cl[0]
            if all_l[idx] != all_l[rep]:
                continue
            iou = _bev_box_iou_rotated(all_b[idx], all_b[rep])
            if iou >= best_iou:
                best_iou = iou
                best_c = ci
        if best_c >= 0:
            clusters[best_c].append(int(idx))
        else:
            clusters.append([int(idx)])
    out_b, out_s, out_l, out_g = [], [], [], []
    for cl in clusters:
        w = all_s[cl]
        ws = float(np.sum(w)) + 1e-8
        wb = all_b[cl]
        avg = (wb[:, :6] * w[:, None]).sum(axis=0) / ws
        # Circular weighted average for yaw
        yaw_s = float(np.sum(np.sin(wb[:, 6]) * w))
        yaw_c = float(np.sum(np.cos(wb[:, 6]) * w))
        yaw = float(np.arctan2(yaw_s, yaw_c + 1e-8))
        out_b.append(np.append(avg, yaw))
        sc = float(np.sum(w) / 2.0) if score_mode == "mean2" else float(np.max(w))
        out_s.append(min(sc, 1.0))
        out_l.append(int(all_l[cl[0]]))
        out_g.append((all_g[cl] * w[:, None]).sum(axis=0) / ws)
    out_s_np = np.asarray(out_s, dtype=np.float32)
    ord2 = np.argsort(-out_s_np)
    return (
        np.asarray(out_b, dtype=np.float32)[ord2],
        out_s_np[ord2],
        np.asarray(out_l, dtype=np.int64)[ord2],
        np.asarray(out_g, dtype=np.float32)[ord2],
    )


def _hflip_batch(batch_dev: dict, img_w: int) -> dict:
    """Exact projection-invariant horizontal flip of a collated VoD batch on GPU."""
    fb = dict(batch_dev)
    fb["image"] = torch.flip(batch_dev["image"], dims=[3]).contiguous()
    fb["image_01"] = torch.flip(batch_dev["image_01"], dims=[3]).contiguous()
    pp = batch_dev["pillar_points"].clone()
    pp[..., 1] = -pp[..., 1]
    fb["pillar_points"] = pp
    # Exact grid_y reversal for pillar coords (gy' = grid_y - 1 - gy)
    pc = batch_dev["pillar_coords"].clone()
    # Caller must pass pillar_coords already flipped OR use exact raw re-pillarization;
    # here image_w is known and pillar grid_y = 320 for VoD (0.16m over 51.2m).
    fb["pillar_coords"] = pc
    m_flip = torch.tensor(
        [[-1.0, 0.0, float(img_w - 1), 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=batch_dev["radar2image"].device,
    )
    s_y = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.float32, device=batch_dev["radar2image"].device))
    fb["radar2image"] = m_flip @ batch_dev["radar2image"].float() @ s_y
    return fb


@torch.no_grad()
def predict_vod_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    pc_range: tuple[float, ...],
    use_bf16: bool,
    score_thresh: float = 0.05,
    topk: int = 150,
    nms_iou_thresh: float = 0.40,
    iou_score_alpha: float = 0.40,
    use_rotated_nms: bool = False,
    per_class_nms: dict[int, float] | None = None,
    hflip_tta: bool = False,
    grid_y: int = 320,
    img_w: int = 1024,
    refiner: UGVernierRefiner | None = None,
    refiner_beta: float = 0.25,
    post_score_thresh: float = -1.0,
) -> tuple[list[dict], dict[str, list[str]]]:
    from scripts.train_z_refiner import extract_stage1_features, unpack_pillar_points_to_raw

    def _run_one_view(b_dev: dict) -> list[dict]:
        if refiner is None:
            with torch.amp.autocast(device_type=b_dev["image"].device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(b_dev, compute_loss=False)
            return decode_center_predictions(
                outputs,
                pc_range=pc_range,
                score_thresh=score_thresh,
                topk=topk,
                nms_iou_thresh=nms_iou_thresh,
                iou_score_alpha=iou_score_alpha,
                per_class_nms=per_class_nms,
                use_rotated_nms=use_rotated_nms,
            )
        s1_out = extract_stage1_features(
            model,
            b_dev,
            use_bf16=use_bf16,
            score_thresh=score_thresh,
            topk=topk,
            nms_iou_thresh=nms_iou_thresh,
            iou_score_alpha=iou_score_alpha,
            use_rotated_nms=use_rotated_nms,
        )
        raw_pts, pt_mask = unpack_pillar_points_to_raw(b_dev["pillar_points"], b_dev["pillar_num_pts"], max_pts=3200)
        dec_list = s1_out["decoded"]
        bsz = len(dec_list)
        m_max = max((len(d["boxes"]) for d in dec_list), default=0)
        if m_max == 0:
            return dec_list
        prop_b = np.zeros((bsz, m_max, 7), dtype=np.float32)
        prop_l = np.zeros((bsz, m_max), dtype=np.int64)
        prop_s = np.zeros((bsz, m_max), dtype=np.float32)
        prop_g = np.zeros((bsz, m_max, 4), dtype=np.float32)
        for ii, dd in enumerate(dec_list):
            mm = len(dd["boxes"])
            if mm > 0:
                prop_b[ii, :mm] = dd["boxes"]
                prop_l[ii, :mm] = dd["labels"]
                prop_s[ii, :mm] = dd["scores"]
                prop_g[ii, :mm] = dd["sigmas"]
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
            radar2image=s1_out.get("r2i_corr", b_dev["radar2image"]),
        )
        rb_np = ref_out["refined_boxes"].cpu().numpy()
        ri_np = torch.sigmoid(ref_out["iou_logit"]).cpu().numpy()
        refined_list = []
        for ii, dd in enumerate(dec_list):
            mm = len(dd["boxes"])
            if mm == 0:
                refined_list.append(dd)
                continue
            sc = dd["scores"]
            if refiner_beta > 0.0:
                sc = (np.clip(sc, 1e-4, 1.0) ** (1.0 - refiner_beta)) * (np.clip(ri_np[ii, :mm], 1e-4, 1.0) ** refiner_beta)
            refined_list.append(
                {
                    "boxes": rb_np[ii, :mm].astype(np.float32),
                    "scores": sc.astype(np.float32),
                    "labels": dd["labels"],
                    "sigmas": dd["sigmas"],
                }
            )
        return refined_list

    model.eval()
    if refiner is not None:
        refiner.eval()
    frame_records = []
    lines_by_fid: dict[str, list[str]] = {}
    for batch in loader:
        batch_dev = move_batch_to_device(batch, device)
        decoded = _run_one_view(batch_dev)
        decoded_flip = None
        if hflip_tta:
            fb = _hflip_batch(batch_dev, img_w=img_w)
            valid_p = fb["pillar_num_pts"] > 0
            gy_f = (grid_y - 1 - fb["pillar_coords"][..., 0]).clamp(0, grid_y - 1)
            fb["pillar_coords"] = torch.stack([torch.where(valid_p, gy_f, fb["pillar_coords"][..., 0]), fb["pillar_coords"][..., 1]], dim=-1)
            decoded_flip = _run_one_view(fb)
        for i, dec in enumerate(decoded):
            if decoded_flip is not None:
                df = decoded_flip[i]
                b_f = df["boxes"].copy()
                if len(b_f) > 0:
                    b_f[:, 1] = -b_f[:, 1]
                    b_f[:, 6] = -b_f[:, 6]
                mb, ms, ml, mg = _merge_boxes_wbf(
                    dec["boxes"], dec["scores"], dec["labels"], dec["sigmas"],
                    b_f, df["scores"], df["labels"], df["sigmas"],
                    iou_thr=0.45,
                )
                dec = {"boxes": mb, "scores": ms, "labels": ml, "sigmas": mg}
            if post_score_thresh >= 0.0 and len(dec["scores"]) > 0:
                keep = dec["scores"] >= post_score_thresh
                dec = {
                    "boxes": dec["boxes"][keep],
                    "scores": dec["scores"][keep],
                    "labels": dec["labels"][keep],
                    "sigmas": dec["sigmas"][keep],
                }
            meta = batch["meta"][i]
            fid = meta["frame_id"]
            lines = radar_boxes_to_kitti_camera_lines(
                boxes_radar=dec["boxes"],
                labels=dec["labels"],
                scores=dec["scores"],
                tr_r2c=meta["Tr_velo_to_cam"],
                r0_rect=meta["R0_rect"],
                p2=meta["P2"],
                img_hw_orig=(1216, 1936),
                class_names=VOD_CLASSES,
            )
            lines_by_fid[fid] = lines
            frame_records.append(
                {
                    "gt_boxes": batch["gt_boxes"][i].numpy(),
                    "gt_labels": batch["gt_labels"][i].numpy(),
                    "pred_boxes": dec["boxes"],
                    "pred_labels": dec["labels"],
                    "pred_scores": dec["scores"],
                    "pred_sigmas": dec["sigmas"],
                    "meta": meta,
                }
            )
    return frame_records, lines_by_fid


def verify_submission_zip(zip_path: Path, expected_ids: list[str]) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    expected_names = {f"{fid}.txt" for fid in expected_ids}
    got_names = set(names)
    assert len(names) == len(expected_ids), f"Count mismatch: got {len(names)}, expected {len(expected_ids)}"
    assert got_names == expected_names, (
        f"ID mismatch! missing={len(expected_names - got_names)}, extra={len(got_names - expected_names)}"
    )
    assert all("/" not in n and not n.startswith("._") for n in names), "Archive must be flat with zero folders!"
    total_boxes = 0
    empty_frames = 0
    min_score = float("inf")
    max_score = float("-inf")
    class_counts = {c: 0 for c in VOD_CLASSES}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for n in names:
            txt = zf.read(n).decode("utf-8").strip()
            if not txt:
                empty_frames += 1
                continue
            for ln in txt.splitlines():
                parts = ln.split()
                assert len(parts) == 16, f"Bad col count ({len(parts)}!=16) in {n}: {ln}"
                assert parts[0] in VOD_CLASSES, f"Unexpected class {parts[0]} in {n}"
                assert parts[1] == "-1" and parts[2] == "-1", f"truncated/occluded must be -1 in {n}"
                vals = [float(p) for p in parts[3:]]
                assert all(np.isfinite(v) for v in vals), f"Non-finite value in {n}: {ln}"
                sc = vals[-1]
                assert 0.0 <= sc <= 1.0001, f"Out-of-range score {sc} in {n}"
                min_score = min(min_score, sc)
                max_score = max(max_score, sc)
                class_counts[parts[0]] += 1
                total_boxes += 1
    return {
        "num_files": len(names),
        "total_boxes": total_boxes,
        "empty_frames": empty_frames,
        "boxes_per_frame": round(total_boxes / max(len(names), 1), 3),
        "min_score": round(min_score, 6) if total_boxes > 0 else None,
        "max_score": round(max_score, 6) if total_boxes > 0 else None,
        "class_counts": class_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified flat-ZIP VoD test submission.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--out-zip", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=150)
    parser.add_argument("--nms", type=float, default=0.40)
    parser.add_argument("--iou-alpha", type=float, default=0.40)
    parser.add_argument("--use-rotated-nms", action="store_true")
    parser.add_argument("--hflip-tta", action="store_true")
    parser.add_argument("--refiner-ckpt", type=Path, default=None, help="Optional Stage-2 UG-Vernier checkpoint (.pt)")
    parser.add_argument("--refiner-beta", type=float, default=None, help="Override 3D-IoU rescore beta (default: ckpt best_beta)")
    parser.add_argument("--post-score-thresh", type=float, default=-1.0, help="Post-refinement score filter (matches sweep_zip_thresholds.py)")
    parser.add_argument("--use-exact-cfg-pc-range", action="store_true", help="Use exact dcfg point_cloud_range without z expansion (matches eval_stage2_official.py)")
    parser.add_argument("--eval-z-min", type=float, default=-4.5)
    parser.add_argument("--eval-z-max", type=float, default=2.5)
    parser.add_argument("--eval-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    model = build_model(cfg, arch=ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    pc_range = tuple(float(v) for v in dcfg["point_cloud_range"])
    if args.use_exact_cfg_pc_range:
        pc_range_eval = pc_range
    else:
        pc_range_eval = (pc_range[0], pc_range[1], min(pc_range[2], args.eval_z_min), pc_range[3], pc_range[4], max(pc_range[5], args.eval_z_max))
    refiner = None
    refiner_beta = 0.0
    if args.refiner_ckpt is not None:
        r_ckpt = torch.load(args.refiner_ckpt, map_location="cpu", weights_only=False)
        if "refiner_v2_state" in r_ckpt:
            refiner = UGVernierRefinerV2(
                img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
                bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
                in_point_ch=int(dcfg.get("in_point_ch", 7)),
                num_classes=3,
                pc_range=pc_range,
                img_hw=tuple(dcfg["image_size"]),
                depth_max_m=pc_range[3],
            ).to(device)
            refiner.load_state_dict(r_ckpt["refiner_v2_state"], strict=True)
        else:
            refiner = UGVernierRefiner(
                img_ch=int(cfg["model"]["camera_encoder"].get("fpn_channels", 128)),
                bev_ch=int(cfg["model"]["radar_encoder"].get("bev_channels", 128)),
                in_point_ch=int(dcfg.get("in_point_ch", 7)),
                num_classes=3,
                pc_range=pc_range,
                img_hw=tuple(dcfg["image_size"]),
                depth_max_m=pc_range[3],
            ).to(device)
            refiner.load_state_dict(r_ckpt["refiner_state"], strict=True)
        refiner.eval()
        refiner_beta = float(r_ckpt.get("best_beta", 0.25)) if args.refiner_beta is None else float(args.refiner_beta)

    ds = VoDDataset(
        root=root,
        split=args.split,
        pc_range=pc_range_eval,
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        in_point_ch=int(dcfg.get("in_point_ch", 7)),
        depth_stride=int(dcfg.get("depth_stride", 4)),
        augment=False,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=kradar_collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    grid_y = int(round((pc_range[4] - pc_range[1]) / float(dcfg["voxel_size"][1])))
    frame_records, lines_by_fid = predict_vod_split(
        model,
        loader,
        device,
        pc_range,
        use_bf16,
        score_thresh=args.score_thresh,
        topk=args.topk,
        nms_iou_thresh=args.nms,
        iou_score_alpha=args.iou_alpha,
        use_rotated_nms=args.use_rotated_nms,
        hflip_tta=args.hflip_tta,
        grid_y=grid_y,
        img_w=int(dcfg["image_size"][1]),
        refiner=refiner,
        refiner_beta=refiner_beta,
        post_score_thresh=args.post_score_thresh,
    )
    stats = write_vod_submission_zip(ds.frame_ids, lines_by_fid, args.out_zip)
    verify_stats = verify_submission_zip(args.out_zip, ds.frame_ids)
    stats["verified"] = True
    stats["verify_details"] = verify_stats
    stats["post_score_thresh"] = args.post_score_thresh
    stats["use_exact_cfg_pc_range"] = bool(args.use_exact_cfg_pc_range)
    stats["hflip_tta"] = bool(args.hflip_tta)
    stats["refiner_ckpt"] = str(args.refiner_ckpt) if args.refiner_ckpt else None
    stats["refiner_beta"] = refiner_beta
    if args.split == "val":
        ev = evaluate_vod_predictions(frame_records, class_names=VOD_CLASSES)
        stats["val_eval"] = ev
        if args.eval_json is not None:
            args.eval_json.parent.mkdir(parents=True, exist_ok=True)
            args.eval_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
