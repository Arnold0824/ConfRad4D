"""Unified Model Factory for ConfRad4D and all Phase 1/2/3 Baselines & Ablations:
- pointpillars_4dr : B1 (Radar-only, StandardPillarEncoder + PointPillarsAnchorHead)
- centerpoint_4dr  : B2 (Radar-only, StandardPillarEncoder + CenterHead)
- pruge_4dr        : Step 2.1 ablation (Radar-only, PRUGE + CenterHead)
- bevfusion_rc     : B3 (R+C, StandardPillarEncoder + rigid BEVFusion concat + CenterHead)
- rcfusion_rep     : B4 (R+C, StandardPillarEncoder + TIM'23 RCFusion interactive BEV fusion + CenterHead)
- lxl_rep          : B5 (R+C, StandardPillarEncoder + T-IV'24 LXL radar-occupancy depth fusion + CenterHead)
- confrad4d        : Proposed ConfRad4D (PRUGE + CameraBranch(Q_cam + Depth) + RGC-Fusion + HeteroscedasticCenterHead)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.camera_branch import CameraBranch
from src.models.heads import HeteroscedasticCenterHead, PointPillarsAnchorHead, SEBEVNeck, SeparateCenterHead, compute_confrad4d_loss
from src.models.pruge import PRUGEEncoder, StandardPillarEncoder
from src.models.rgc_fusion import RGCBEVFusion


SUPPORTED_ARCHITECTURES = (
    "pointpillars_4dr",
    "centerpoint_4dr",
    "pruge_4dr",
    "bevfusion_rc",
    "rcfusion_rep",
    "lxl_rep",
    "confrad4d",
)


class ConfRad4DDetector(nn.Module):
    """Unified LiDAR-free 4D Radar / Radar-Camera 3D Detector & GUM Metrology Network."""

    def __init__(self, cfg: dict[str, Any], arch: str | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.arch = (arch or cfg["model"].get("name", "confrad4d")).lower()
        if self.arch not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture '{self.arch}'. Choose from {SUPPORTED_ARCHITECTURES}.")

        data_cfg = cfg["data"]
        model_cfg = cfg["model"]
        self.pc_range = tuple(float(v) for v in data_cfg["point_cloud_range"])
        voxel_size = tuple(float(v) for v in data_cfg["voxel_size"])
        self.grid_x = int(round((self.pc_range[3] - self.pc_range[0]) / voxel_size[0]))
        self.grid_y = int(round((self.pc_range[4] - self.pc_range[1]) / voxel_size[1]))
        self.bev_stride = int(model_cfg["radar_encoder"].get("bev_stride", 2))
        self.bev_hw = (self.grid_y // self.bev_stride, self.grid_x // self.bev_stride)
        self.img_hw = (int(data_cfg["image_size"][0]), int(data_cfg["image_size"][1]))
        self.num_classes = len(data_cfg["classes"])
        self.loss_weights = dict(cfg.get("loss", {}))

        bev_ch = int(model_cfg["radar_encoder"].get("bev_channels", 128))
        in_point_ch = int(data_cfg.get("in_point_ch", 5))

        # 1. Radar Encoder
        use_pruge = self.arch in ("pruge_4dr", "confrad4d") and model_cfg["radar_encoder"].get("type", "PRUGE") == "PRUGE"
        if use_pruge:
            self.radar_encoder: nn.Module = PRUGEEncoder(
                in_point_ch=in_point_ch,
                pillar_ch=64,
                bev_ch=bev_ch,
                grid_y=self.grid_y,
                grid_x=self.grid_x,
                use_spherical_physics=bool(model_cfg["radar_encoder"].get("use_spherical_physics", True)),
                use_inverse_variance_pooling=bool(model_cfg["radar_encoder"].get("use_inverse_variance_pooling", True)),
                zero_init_residual=bool(model_cfg["radar_encoder"].get("zero_init_residual", True)),
                max_range_m=self.pc_range[3],
                bev_stride=self.bev_stride,
                use_pillar_z_stats=bool(model_cfg["radar_encoder"].get("use_pillar_z_stats", False)),
                use_ug_splat=bool(model_cfg["radar_encoder"].get("use_ug_splat", False)),
                pc_range=self.pc_range,
                ug_z_bands=int(model_cfg["radar_encoder"].get("ug_z_bands", 6)),
            )
        else:
            self.radar_encoder = StandardPillarEncoder(
                in_point_ch=in_point_ch,
                pillar_ch=64,
                bev_ch=bev_ch,
                grid_y=self.grid_y,
                grid_x=self.grid_x,
                bev_stride=self.bev_stride,
            )

        # 2. Optional Camera Branch & Fusion Module
        self.use_camera = self.arch in ("bevfusion_rc", "rcfusion_rep", "lxl_rep", "confrad4d")
        if self.use_camera:
            cam_cfg = model_cfg["camera_encoder"]
            fus_cfg = model_cfg["fusion"]
            fpn_ch = int(cam_cfg.get("fpn_channels", 128))
            self.camera_branch: nn.Module | None = CameraBranch(
                backbone=str(cam_cfg.get("backbone", "resnet34")),
                pretrained=bool(cam_cfg.get("pretrained", True)),
                fpn_ch=fpn_ch,
                use_noref_quality_head=bool(cam_cfg.get("use_noref_quality_head", True)) and (self.arch == "confrad4d"),
                depth_max_m=self.pc_range[3],
                use_dist_depth=bool(cam_cfg.get("use_dist_depth", False)),
                depth_bins=int(cam_cfg.get("depth_bins", 48)),
                use_p2_fpn=bool(cam_cfg.get("use_p2_fpn", False)),
                num_classes=self.num_classes,
                use_aux_2d_seg=bool(cam_cfg.get("use_aux_2d_seg", False)),
                drop_path_rate=float(cam_cfg.get("drop_path_rate", 0.0)),
            )
            mode_map = {
                "confrad4d": "rgc_fusion",
                "bevfusion_rc": "bevfusion",
                "rcfusion_rep": "rcfusion",
                "lxl_rep": "lxl",
            }
            self.fusion: nn.Module | None = RGCBEVFusion(
                bev_ch=bev_ch,
                img_ch=fpn_ch,
                pc_range=self.pc_range,
                bev_hw=self.bev_hw,
                img_hw=self.img_hw,
                height_anchors=int(fus_cfg.get("height_anchors", 4)),
                local_offset_max_px=float(fus_cfg.get("local_offset_max_px", 16.0)),
                temperature=float(fus_cfg.get("temperature", 1.0)),
                use_local_offset=bool(fus_cfg.get("use_local_offset", True)),
                use_inverse_variance_gating=bool(fus_cfg.get("use_inverse_variance_gating", True)),
                mode=mode_map[self.arch],
                use_prob_depth_lift=bool(fus_cfg.get("use_prob_depth_lift", False)),
                depth_max_m=self.pc_range[3],
                use_height_concat=bool(fus_cfg.get("use_height_concat", False)),
                use_cm_offset=bool(fus_cfg.get("use_cm_offset", False)),
                use_fixed_gate_with_res=bool(fus_cfg.get("use_fixed_gate_with_res", False)),
                use_so3_calib=bool(fus_cfg.get("use_so3_calib", False)),
                so3_max_deg=float(fus_cfg.get("so3_max_deg", 4.0)),
                so3_mode=str(fus_cfg.get("so3_mode", "v1")),
                so3_coarse_span_deg=fus_cfg.get("so3_coarse_span_deg", None),
                so3_fine_span_deg=fus_cfg.get("so3_fine_span_deg", None),
                so3_n_ticks=fus_cfg.get("so3_n_ticks", None),
                use_raw_blackout_guard=bool(fus_cfg.get("use_raw_blackout_guard", False)),
                use_spatial_patch_gate=bool(fus_cfg.get("use_spatial_patch_gate", False)),
            )
        else:
            self.camera_branch = None
            self.fusion = None

        # 3. Shared BEV Neck & Detection / Metrology Head
        self.bev_neck = SEBEVNeck(bev_ch, drop_prob=float(model_cfg.get("bev_dropout", 0.0)))
        head_cfg = model_cfg["head"]
        # Clean single-factor isolation: pruge_4dr defaults to NO het head unless explicitly requested
        if "use_het_head" in head_cfg and head_cfg["use_het_head"] is not None:
            self.use_het_head = bool(head_cfg["use_het_head"]) and (self.arch != "pointpillars_4dr")
        else:
            self.use_het_head = bool(head_cfg.get("predict_log_sigma", True)) and (self.arch == "confrad4d")

        if self.arch == "pointpillars_4dr":
            self.head: nn.Module = PointPillarsAnchorHead(in_ch=bev_ch, num_classes=self.num_classes)
        elif bool(head_cfg.get("use_separate_head", False)):
            ds_name = str(cfg.get("dataset_name", "")).lower()
            if "vod" in ds_name or "delft" in ds_name:
                dim_priors = [(3.9, 1.6, 1.56), (0.8, 0.6, 1.73), (1.76, 0.6, 1.73)]
                z_priors = [-0.55, -0.55, -0.55]
            else:
                # Empirical seq_train medians (zero test/cal leakage; includes Z_OFFSET_LIDAR_TO_RADAR=+0.7m)
                dim_priors = [(4.63, 2.33, 2.12), (7.88, 2.95, 3.64)]
                z_priors = [0.48, 1.55]
            self.head = SeparateCenterHead(
                in_ch=bev_ch,
                num_classes=self.num_classes,
                predict_log_sigma=self.use_het_head,
                log_sigma_clamp=tuple(head_cfg.get("log_sigma_clamp", [-4.0, 2.5])),
                detach_sigma_branch=bool(head_cfg.get("detach_sigma_branch", False)),
                xy_overshoot=float(head_cfg.get("xy_overshoot", 0.0)),
                class_dim_priors=dim_priors,
                class_z_priors=z_priors,
                head_dropout=float(head_cfg.get("head_dropout", 0.0)),
            )
        else:
            self.head = HeteroscedasticCenterHead(
                in_ch=bev_ch,
                num_classes=self.num_classes,
                predict_log_sigma=self.use_het_head,
                log_sigma_clamp=tuple(head_cfg.get("log_sigma_clamp", [-4.0, 2.5])),
                detach_sigma_branch=bool(head_cfg.get("detach_sigma_branch", False)),
                xy_overshoot=float(head_cfg.get("xy_overshoot", 0.0)),
            )

    def forward_tensors(
        self,
        pillar_points: torch.Tensor,
        pillar_coords: torch.Tensor,
        pillar_num_pts: torch.Tensor,
        image: torch.Tensor | None = None,
        image_01: torch.Tensor | None = None,
        radar2image: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pure-tensor forward interface (directly used by static ONNX/TensorRT export)."""
        f_r, u_r = self.radar_encoder(pillar_points, pillar_coords, pillar_num_pts)

        aux: dict[str, torch.Tensor] = {"u_r": u_r}
        if self.use_camera:
            assert image is not None and image_01 is not None and radar2image is not None
            f_img, q_cam, pred_depth, depth_logits = self.camera_branch(image, image_01)
            fus = self.fusion(f_r, u_r, f_img, q_cam, pred_depth, radar2image, depth_logits=depth_logits, image_01=image_01)
            f_bev = fus["f_fuse"]
            aux.update(
                {
                    "g_r": fus["g_r"],
                    "g_c": fus["g_c"],
                    "u_c": fus["u_c"],
                    "q_cam": q_cam,
                    "pred_depth": pred_depth,
                }
            )
            if depth_logits is not None:
                aux["depth_logits"] = depth_logits
            if "so3_pred_deg" in fus:
                aux["so3_pred_deg"] = fus["so3_pred_deg"]
            if "so3_coarse_deg" in fus:
                aux["so3_coarse_deg"] = fus["so3_coarse_deg"]
            aux_fg = self.camera_branch.compute_aux_fg_logits(f_img)
            if aux_fg is not None:
                aux["aux_fg_logits"] = aux_fg
        else:
            f_bev = f_r
            aux["g_r"] = torch.ones_like(u_r)
            aux["g_c"] = torch.zeros_like(u_r)

        f_bev = self.bev_neck(f_bev)
        preds = self.head(f_bev)
        preds.update(aux)
        return preds

    def forward(self, batch: dict[str, Any], compute_loss: bool = False) -> dict[str, torch.Tensor]:
        outputs = self.forward_tensors(
            pillar_points=batch["pillar_points"],
            pillar_coords=batch["pillar_coords"],
            pillar_num_pts=batch["pillar_num_pts"],
            image=batch.get("image"),
            image_01=batch.get("image_01"),
            radar2image=batch.get("radar2image"),
        )
        if compute_loss:
            losses = compute_confrad4d_loss(
                outputs=outputs,
                batch=batch,
                pc_range=self.pc_range,
                num_classes=self.num_classes,
                loss_weights=self.loss_weights,
                use_het_loss=self.use_het_head,
                use_camera_losses=self.use_camera,
            )
            if "so3_pred_deg" in outputs and "ext_jitter_deg" in batch:
                lam_so3 = float(self.loss_weights.get("lambda_so3", 1.0))
                gt_so3 = batch["ext_jitter_deg"].to(outputs["so3_pred_deg"].device, dtype=torch.float32)
                if "so3_coarse_deg" in outputs:
                    l_fine = torch.nn.functional.smooth_l1_loss(outputs["so3_pred_deg"].float(), gt_so3, beta=0.10)
                    l_coarse = torch.nn.functional.smooth_l1_loss(outputs["so3_coarse_deg"].float(), gt_so3, beta=0.25)
                    l_so3 = l_fine + 0.5 * l_coarse
                else:
                    l_so3 = torch.nn.functional.smooth_l1_loss(outputs["so3_pred_deg"].float(), gt_so3, beta=0.25)
                losses["loss_so3"] = l_so3
                losses["loss"] = losses["loss"] + lam_so3 * l_so3
            outputs.update(losses)
        return outputs


def build_model(cfg: dict[str, Any], arch: str | None = None) -> ConfRad4DDetector:
    return ConfRad4DDetector(cfg, arch=arch)
