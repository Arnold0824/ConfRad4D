"""Lightweight Visual Branch (ResNet-18/34 / ConvNeXt-Tiny + FPN),
No-Reference Physical Visual Quality Head (Q_cam), and Radar-Anchored Depth Head (Zero-LiDAR).

All operators are 100% TensorRT FP16/INT8 friendly.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pruge import ConvBNAct


class NoRefVisualQualityHead(nn.Module):
    """Computes physical visual degradation maps (Laplacian sharpness, Michelson contrast, luminance/dark channel)
    using fixed Conv2d / AvgPool2d / MaxPool2d (<0.1 ms, 100% TRT-native), fused with FPN semantics to predict Q_cam.
    """

    def __init__(self, fpn_ch: int = 128) -> None:
        super().__init__()
        lap_kernel = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap_kernel, persistent=False)
        self.head = nn.Sequential(
            ConvBNAct(fpn_ch + 3, 32, k=3, s=1, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def extract_physical_quality_maps(self, image_01: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        # Grayscale luminance [B, 1, H, W]
        gray = 0.299 * image_01[:, 0:1] + 0.587 * image_01[:, 1:2] + 0.114 * image_01[:, 2:3]

        # 1. Local Laplacian sharpness energy (drops sharply under blur / heavy snow / dense fog)
        # Exact bit-equivalent 4-neighbor shift form of [[0,-1,0],[-1,4,-1],[0,-1,0]] with zero pad
        # (eliminates ~20 ms unaligned 1->1 Conv2d overhead on TensorRT 8.5 / Jetson Orin NX).
        gray_pad = F.pad(gray, (1, 1, 1, 1), mode="constant", value=0.0)
        lap = (
            4.0 * gray
            - gray_pad[:, :, :-2, 1:-1]
            - gray_pad[:, :, 2:, 1:-1]
            - gray_pad[:, :, 1:-1, :-2]
            - gray_pad[:, :, 1:-1, 2:]
        )
        sharpness = torch.log1p(F.avg_pool2d(lap * lap, kernel_size=8, stride=8) * 100.0)

        # 2. Local Michelson contrast (max - min) / (max + min + eps)
        loc_max = F.max_pool2d(gray, kernel_size=8, stride=8)
        loc_min = -F.max_pool2d(-gray, kernel_size=8, stride=8)
        contrast = (loc_max - loc_min) / (loc_max + loc_min + 1e-4)

        # 3. Local dark-channel / illumination proxy (drops in dark night & camera blackout)
        min_rgb = image_01.min(dim=1, keepdim=True).values
        illum = F.avg_pool2d(min_rgb, kernel_size=8, stride=8)

        phys = torch.cat([sharpness, contrast, illum], dim=1)
        if phys.shape[2:] != target_hw:
            phys = F.interpolate(phys, size=target_hw, mode="bilinear", align_corners=False)
        return phys

    def forward(self, f_img: torch.Tensor, image_01: torch.Tensor) -> torch.Tensor:
        phys = self.extract_physical_quality_maps(image_01, f_img.shape[2:])
        return torch.sigmoid(self.head(torch.cat([f_img, phys], dim=1)))


class CameraBranch(nn.Module):
    """Multi-scale visual encoder outputting FPN features (1/8 or 1/4 stride), Q_cam quality map,
    and sparse-radar-anchored metric depth (scalar regression OR LSS-style D-bin categorical distribution).
    """

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained: bool = True,
        fpn_ch: int = 128,
        use_noref_quality_head: bool = True,
        depth_max_m: float = 72.0,
        use_dist_depth: bool = False,
        depth_bins: int = 48,
        use_p2_fpn: bool = False,
        num_classes: int = 3,
        use_aux_2d_seg: bool = False,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.depth_max_m = float(depth_max_m)
        self.use_noref_quality_head = use_noref_quality_head
        self.use_dist_depth = bool(use_dist_depth)
        self.depth_bins = int(depth_bins)
        self.use_p2_fpn = bool(use_p2_fpn)
        self.use_aux_2d_seg = bool(use_aux_2d_seg)

        # Use strides (4, 8, 16, 32) when use_p2_fpn=True else (8, 16, 32)
        if self.use_p2_fpn:
            out_indices = (0, 1, 2, 3) if "convnext" in backbone.lower() else (1, 2, 3, 4)
        else:
            out_indices = (1, 2, 3) if "convnext" in backbone.lower() else (2, 3, 4)
        timm_kwargs = {"pretrained": pretrained, "features_only": True, "out_indices": out_indices}
        if float(drop_path_rate) > 0.0 and ("convnext" in backbone.lower() or "swin" in backbone.lower() or "eva" in backbone.lower()):
            timm_kwargs["drop_path_rate"] = float(drop_path_rate)
        self.encoder = timm.create_model(backbone, **timm_kwargs)
        # Honor non-ImageNet timm normalization (e.g., OpenAI CLIP mean/std on clip_laion2b backbones)
        # using non-persistent buffers so existing checkpoints remain 100% state_dict compatible.
        dc = getattr(self.encoder, "default_cfg", {}) or {}
        cfg_mean = tuple(float(x) for x in dc.get("mean", (0.485, 0.456, 0.406)))
        cfg_std = tuple(float(x) for x in dc.get("std", (0.229, 0.224, 0.225)))
        im_mean, im_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        self.use_custom_norm = (
            max(abs(a - b) for a, b in zip(cfg_mean, im_mean)) > 1e-3
            or max(abs(a - b) for a, b in zip(cfg_std, im_std)) > 1e-3
        )
        self.register_buffer("_norm_mean", torch.tensor(cfg_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_norm_std", torch.tensor(cfg_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        chs = self.encoder.feature_info.channels()
        if self.use_p2_fpn:
            self.lat2 = nn.Conv2d(chs[0], fpn_ch, kernel_size=1, bias=False)
            self.lat3 = nn.Conv2d(chs[1], fpn_ch, kernel_size=1, bias=False)
            self.lat4 = nn.Conv2d(chs[2], fpn_ch, kernel_size=1, bias=False)
            self.lat5 = nn.Conv2d(chs[3], fpn_ch, kernel_size=1, bias=False)
        else:
            self.lat2 = None
            self.lat3 = nn.Conv2d(chs[0], fpn_ch, kernel_size=1, bias=False)
            self.lat4 = nn.Conv2d(chs[1], fpn_ch, kernel_size=1, bias=False)
            self.lat5 = nn.Conv2d(chs[2], fpn_ch, kernel_size=1, bias=False)
        self.fpn_out = ConvBNAct(fpn_ch, fpn_ch, k=3, s=1, p=1)

        self.quality_head = NoRefVisualQualityHead(fpn_ch) if use_noref_quality_head else None
        if self.use_dist_depth:
            centers = torch.linspace(2.0, self.depth_max_m, self.depth_bins, dtype=torch.float32)
            self.register_buffer("depth_bin_centers", centers, persistent=False)
            self.depth_head = nn.Sequential(
                ConvBNAct(fpn_ch, 96, k=3, s=1, p=1),
                ConvBNAct(96, 96, k=3, s=1, p=1),
                nn.Conv2d(96, self.depth_bins, kernel_size=1),
            )
        else:
            self.depth_bin_centers = None
            self.depth_head = nn.Sequential(
                ConvBNAct(fpn_ch, 64, k=3, s=1, p=1),
                nn.Conv2d(64, 1, kernel_size=1),
            )

        # Training-only 2D foreground semantic head (0 ms inference cost, zero LiDAR!)
        if self.use_aux_2d_seg:
            self.aux_fg_head: nn.Module | None = nn.Sequential(
                ConvBNAct(fpn_ch, 64, k=3, s=1, p=1),
                nn.Conv2d(64, int(num_classes), kernel_size=1),
            )
            nn.init.constant_(self.aux_fg_head[-1].bias, -2.19)
        else:
            self.aux_fg_head = None

    def forward(
        self,
        image: torch.Tensor,
        image_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        enc_in = (image_01 - self._norm_mean.to(dtype=image_01.dtype)) / self._norm_std.to(dtype=image_01.dtype) if self.use_custom_norm else image
        feats = self.encoder(enc_in)
        if self.use_p2_fpn:
            c2, c3, c4, c5 = feats
            p5 = self.lat5(c5)
            p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="bilinear", align_corners=False)
            p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
            p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
            f_img = self.fpn_out(p2)  # [B, fpn_ch, H/4, W/4]
        else:
            c3, c4, c5 = feats
            p5 = self.lat5(c5)
            p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="bilinear", align_corners=False)
            p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
            f_img = self.fpn_out(p3)  # [B, fpn_ch, H/8, W/8]

        if self.quality_head is not None:
            q_cam = self.quality_head(f_img, image_01)
        else:
            q_cam = torch.ones((f_img.shape[0], 1, f_img.shape[2], f_img.shape[3]), device=f_img.device, dtype=f_img.dtype)

        if self.use_dist_depth:
            depth_logits = self.depth_head(f_img)  # [B, D, H, W]
            depth_probs = F.softmax(depth_logits.float(), dim=1)
            centers = self.depth_bin_centers.view(1, -1, 1, 1).to(device=f_img.device, dtype=torch.float32)
            pred_depth = (depth_probs * centers).sum(dim=1, keepdim=True).to(dtype=f_img.dtype)
            return f_img, q_cam, pred_depth, depth_logits
        else:
            pred_depth = torch.sigmoid(self.depth_head(f_img)) * self.depth_max_m
            return f_img, q_cam, pred_depth, None

    def compute_aux_fg_logits(self, f_img: torch.Tensor) -> torch.Tensor | None:
        if self.aux_fg_head is not None and self.training:
            return self.aux_fg_head(f_img)
        return None
