#!/usr/bin/env python3
"""Official unmodified TU Delft do_eval (R11 & R40) for Stage-1 and Stage-2 (UG-Vernier) models.

Evaluates:
  - Stage-1 checkpoints (e.g., lxl_s17, v18b_pjs_ema with rotated NMS check)
  - Stage-2 UG-Vernier checkpoints (e.g., v19 on v18_cnxt, v20 on v18b_cnxt, UG-Vernier on BEVF s16)
    propagating calibrated r2i_corr directly from Stage-1 into the refiner.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_vod_stress_parallel import _eval_one_zip_worker
from scripts.train import move_batch_to_device
from scripts.train_z_refiner import extract_stage1_features, unpack_pillar_points_to_raw
from src.datasets.kradar_dataset import kradar_collate_fn
from src.datasets.vod_dataset import VoDDataset
from src.evaluation.vod_eval import radar_boxes_to_kitti_camera_lines, write_vod_submission_zip
from src.models.confrad4d import build_model
from src.models.heads import decode_center_predictions
from src.models.z_refiner import UGVernierRefiner
from src.models.z_refiner_v2 import UGVernierRefinerV2


def _parse_deg(spec: str) -> tuple[float, float, float] | None:
    if spec == "clean":
        return None
    parts = [float(x) for x in spec.split(",")]
    if len(parts) == 1:
        return (parts[0], parts[0], 0.0)
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid deg spec: {spec}")


def dump_stage1_zip(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    mtag: str,
    stag: str,
    ext_deg: tuple[float, float, float] | None,
    zip_dir: Path,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    num_workers: int,
    use_rotated_nms: bool,
    seed: int,
) -> dict[str, Any]:
    dcfg = cfg["data"]
    root = ROOT / dcfg["root"]
    ds = VoDDataset(
        root=root,
        split="val",
        pc_range=dcfg["point_cloud_range"],
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        in_point_ch=int(dcfg.get("in_point_ch", 7)),
        depth_stride=int(dcfg.get("depth_stride", 4)),
        augment=False,
        seed=seed,
        stress_extrinsic_deg=ext_deg,
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"),
    )
    preds_by_fid: dict[str, list[str]] = {}
    grs, so3_errs, losses = [], [], []
    with torch.no_grad():
        for b in dl:
            bd = move_batch_to_device(b, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                o = model(bd, compute_loss=True)
            losses.append(float(o["loss"].detach().cpu()))
            grs.append(o["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy())
            if "so3_pred_deg" in o and "ext_jitter_deg" in bd:
                gt_so3 = bd["ext_jitter_deg"].float()
                so3_errs.append((o["so3_pred_deg"].float() - gt_so3).abs().mean(dim=-1).cpu().numpy())
            decs = decode_center_predictions(
                o,
                pc_range=tuple(dcfg["point_cloud_range"]),
                score_thresh=0.05,
                topk=150,
                nms_iou_thresh=0.40,
                iou_score_alpha=0.40,
                use_rotated_nms=use_rotated_nms,
            )
            for i, dec in enumerate(decs):
                meta = b["meta"][i]
                fid = str(meta["frame_id"])
                preds_by_fid[fid] = radar_boxes_to_kitti_camera_lines(
                    dec["boxes"], dec["labels"], dec["scores"],
                    meta["Tr_velo_to_cam"], meta["R0_rect"], meta["P2"],
                )
    zpath = zip_dir / f"{mtag}__{stag}.zip"
    write_vod_submission_zip(ds.frame_ids, preds_by_fid, zpath)
    grm = round(float(np.concatenate(grs).mean()), 4)
    return {
        "model": mtag,
        "scenario": stag,
        "zip_path": str(zpath),
        "label_dir": str(root / "training" / "label_2"),
        "fids": ds.frame_ids,
        "val_loss": round(float(np.mean(losses)), 4),
        "g_r_mean": grm,
        "g_c_mean": round(1.0 - grm, 4),
        "so3_mae_deg": round(float(np.concatenate(so3_errs).mean()), 4) if so3_errs else None,
        "use_rotated_nms": use_rotated_nms,
        "beta": None,
    }


def dump_stage2_zip(
    s1_model: torch.nn.Module,
    refiner: UGVernierRefiner,
    s1_cfg: dict[str, Any],
    beta: float,
    mtag: str,
    stag: str,
    ext_deg: tuple[float, float, float] | None,
    zip_dir: Path,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    num_workers: int,
    use_rotated_nms: bool,
    seed: int,
) -> dict[str, Any]:
    dcfg = s1_cfg["data"]
    root = ROOT / dcfg["root"]
    ds = VoDDataset(
        root=root,
        split="val",
        pc_range=tuple(dcfg["point_cloud_range"]),
        voxel_size=dcfg["voxel_size"],
        max_pillars=dcfg["max_pillars"],
        max_points_per_pillar=dcfg["max_points_per_pillar"],
        image_size=tuple(dcfg["image_size"]),
        in_point_ch=int(dcfg.get("in_point_ch", 7)),
        depth_stride=int(dcfg.get("depth_stride", 4)),
        augment=False,
        seed=seed,
        stress_extrinsic_deg=ext_deg,
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=kradar_collate_fn, pin_memory=(device.type == "cuda"),
    )
    preds_by_fid: dict[str, list[str]] = {}
    grs, so3_errs = [], []
    with torch.no_grad():
        for b in dl:
            bd = move_batch_to_device(b, device)
            s1_out = extract_stage1_features(
                s1_model,
                bd,
                use_bf16=use_bf16,
                score_thresh=0.05,
                topk=150,
                nms_iou_thresh=0.40,
                iou_score_alpha=0.40,
                use_rotated_nms=use_rotated_nms,
            )
            if "g_r" in s1_out and s1_out["g_r"] is not None:
                grs.append(s1_out["g_r"].detach().float().mean(dim=(1, 2, 3)).cpu().numpy())
            if "so3_pred_deg" in s1_out and s1_out["so3_pred_deg"] is not None and "ext_jitter_deg" in bd:
                so3_errs.append((s1_out["so3_pred_deg"].float() - bd["ext_jitter_deg"].float()).abs().mean(dim=-1).cpu().numpy())

            raw_pts, pt_mask = unpack_pillar_points_to_raw(bd["pillar_points"], bd["pillar_num_pts"], max_pts=3200)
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
                m = len(d["boxes"])
                boxes_r = rb_np[i, :m] if m > 0 else d["boxes"]
                if beta <= 0.0 or m == 0:
                    sc = d["scores"]
                else:
                    iou_r = np.clip(ri_np[i, :m], 1e-4, 1.0)
                    sc = ((np.clip(d["scores"], 1e-4, 1.0) ** (1.0 - beta)) * (iou_r ** beta)).astype(np.float32)
                meta = b["meta"][i]
                fid = str(meta["frame_id"])
                preds_by_fid[fid] = radar_boxes_to_kitti_camera_lines(
                    boxes_r, d["labels"], sc,
                    meta["Tr_velo_to_cam"], meta["R0_rect"], meta["P2"],
                )

    zpath = zip_dir / f"{mtag}__{stag}.zip"
    write_vod_submission_zip(ds.frame_ids, preds_by_fid, zpath)
    grm = round(float(np.concatenate(grs).mean()), 4) if grs else None
    return {
        "model": mtag,
        "scenario": stag,
        "zip_path": str(zpath),
        "label_dir": str(root / "training" / "label_2"),
        "fids": ds.frame_ids,
        "val_loss": None,
        "g_r_mean": grm,
        "g_c_mean": round(1.0 - grm, 4) if grm is not None else None,
        "so3_mae_deg": round(float(np.concatenate(so3_errs).mean()), 4) if so3_errs else None,
        "use_rotated_nms": use_rotated_nms,
        "beta": beta,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--spec", action="append", required=True,
                        help="tag|s1|ckpt|scenarios|rot_nms  OR  tag|s2|refiner_ckpt|scenarios|rot_nms|beta_override")
    parser.add_argument("--tag-out", type=str, default="stage2_official_r11_r40")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out_dir = args.out_dir
    zip_dir = out_dir / "zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    loaded_s1: dict[str, tuple[torch.nn.Module, dict[str, Any], int]] = {}

    def get_s1(ckpt_path: str) -> tuple[torch.nn.Module, dict[str, Any], int]:
        if ckpt_path not in loaded_s1:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ck["cfg"]
            m = build_model(cfg, arch=ck["arch"]).to(device)
            m.load_state_dict(ck["model_state"])
            m.eval()
            loaded_s1[ckpt_path] = (m, cfg, int(ck.get("seed", 20261215)))
        return loaded_s1[ckpt_path]

    for raw in args.spec:
        parts = raw.split("|")
        mtag, kind, ckpt_p, scens_str, rot_str = parts[:5]
        use_rot = rot_str.lower() in ("1", "true", "yes")
        scens = [s.strip() for s in scens_str.split(",") if s.strip()]
        if kind == "s1":
            m, cfg, seed = get_s1(ckpt_p)
            for sc in scens:
                if ":" in sc:
                    stag, deg_s = sc.split(":", 1)
                else:
                    stag, deg_s = sc, sc
                ext_deg = _parse_deg(deg_s)
                t = dump_stage1_zip(
                    m, cfg, mtag, stag, ext_deg, zip_dir, device, use_bf16,
                    args.batch_size, args.num_workers, use_rot, seed,
                )
                tasks.append(t)
                print(f"  [DUMP S1] {mtag}__{stag} rot={use_rot} gr={t['g_r_mean']} so3={t['so3_mae_deg']}", flush=True)
        elif kind in ("s2", "s2v2"):
            rck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            s1_ckpt_p = str(Path(rck["stage1_ckpt"]))
            if not Path(s1_ckpt_p).is_absolute():
                s1_ckpt_p = str(ROOT / s1_ckpt_p)
            s1_m, s1_cfg, seed = get_s1(s1_ckpt_p)
            dcfg = s1_cfg["data"]
            in_ch = int(dcfg.get("in_point_ch", 7))
            pc_range_s1 = tuple(dcfg["point_cloud_range"])
            img_hw = tuple(dcfg["image_size"])
            img_ch = int(s1_cfg["model"]["camera_encoder"].get("fpn_channels", 128))
            bev_ch = int(s1_cfg["model"]["radar_encoder"].get("bev_channels", 128))
            if kind == "s2v2" or "refiner_v2_state" in rck:
                refiner = UGVernierRefinerV2(
                    img_ch=img_ch, bev_ch=bev_ch, in_point_ch=in_ch, num_classes=3,
                    pc_range=pc_range_s1, img_hw=img_hw, depth_max_m=pc_range_s1[3],
                ).to(device)
                refiner.load_state_dict(rck["refiner_v2_state"])
            else:
                refiner = UGVernierRefiner(
                    img_ch=img_ch, bev_ch=bev_ch, in_point_ch=in_ch, num_classes=3,
                    pc_range=pc_range_s1, img_hw=img_hw, depth_max_m=pc_range_s1[3],
                ).to(device)
                refiner.load_state_dict(rck["refiner_state"])
            refiner.eval()
            beta = float(parts[5]) if len(parts) > 5 and parts[5] != "" else float(rck.get("best_beta", 0.0))
            for sc in scens:
                if ":" in sc:
                    stag, deg_s = sc.split(":", 1)
                else:
                    stag, deg_s = sc, sc
                ext_deg = _parse_deg(deg_s)
                t = dump_stage2_zip(
                    s1_m, refiner, s1_cfg, beta, mtag, stag, ext_deg, zip_dir, device, use_bf16,
                    args.batch_size, args.num_workers, use_rot, seed,
                )
                tasks.append(t)
                print(f"  [DUMP S2] {mtag}__{stag} rot={use_rot} beta={beta:.2f} gr={t['g_r_mean']} so3={t['so3_mae_deg']}", flush=True)
        else:
            raise ValueError(f"Unknown kind: {kind}")

    rows = []
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        futs = [ex.submit(_eval_one_zip_worker, t) for t in tasks]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(
                f"  [EVAL] {r['model']:24s} {r['scenario']:10s} | "
                f"EAA R11={r['eaa_r11_map3d']:.2f} R40={r['eaa_r40_map3d']:.2f} "
                f"BEV={r['eaa_r11_bev']:.2f}/{r['eaa_r40_bev']:.2f} | "
                f"DC R11={r['dc_r11_map3d']:.2f} R40={r['dc_r40_map3d']:.2f}",
                flush=True,
            )

    rows.sort(key=lambda x: (x["model"], x["scenario"]))
    (out_dir / f"{args.tag_out}.json").write_text(json.dumps(rows, indent=2))
    with (out_dir / f"{args.tag_out}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"ALL_DONE_{args.tag_out}", flush=True)


if __name__ == "__main__":
    main()
