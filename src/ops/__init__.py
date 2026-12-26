"""Standalone pure-CUDA ctypes loader for fused UG-Vernier kernel (zero PyTorch/ninja mismatch).

Builds identically with `nvcc -O3 -shared -Xcompiler -fPIC` on both A100 (sm_80) and Jetson Orin NX (sm_87).
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import torch

_LIB: ctypes.CDLL | None = None
_BUILD_FAILED: bool = False


def load_ug_vernier_cuda(verbose: bool = False, arch: str | None = None) -> ctypes.CDLL | None:
    """Compile (if missing) and load `libug_vernier_cuda.so` via ctypes."""
    global _LIB, _BUILD_FAILED
    if _LIB is not None:
        return _LIB
    if _BUILD_FAILED or not torch.cuda.is_available():
        return None
    src_path = Path(__file__).with_name("ug_vernier_cuda.cu")
    so_path = Path(__file__).with_name("libug_vernier_cuda.so")
    if not so_path.exists() or so_path.stat().st_mtime < src_path.stat().st_mtime:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            _BUILD_FAILED = True
            return None
        if arch is None:
            major, minor = torch.cuda.get_device_capability()
            arch = f"sm_{major}{minor}"
        cmd = [
            nvcc,
            "-O3",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            f"-arch={arch}",
            "-o",
            str(so_path),
            str(src_path),
        ]
        if verbose:
            print(f"[ug_vernier_cuda] Building: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            _BUILD_FAILED = True
            if verbose:
                print(f"[ug_vernier_cuda] Build failed:\n{proc.stderr}")
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.ug_vernier_radar_features_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ug_vernier_radar_features_launch.restype = ctypes.c_int
    _LIB = lib
    return _LIB


def ug_vernier_radar_features(
    proposals: torch.Tensor,
    raw_points: torch.Tensor,
    pt_mask: torch.Tensor,
    dz_grid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Launch fused CUDA kernel on current PyTorch CUDA stream; returns None if unavailable."""
    lib = load_ug_vernier_cuda()
    if lib is None or not proposals.is_cuda:
        return None
    p_c = proposals.detach()
    if p_c.dtype != torch.float32:
        p_c = p_c.to(torch.float32)
    if not p_c.is_contiguous():
        p_c = p_c.contiguous()
    pts_c = raw_points.detach()
    if pts_c.dtype != torch.float32:
        pts_c = pts_c.to(torch.float32)
    if not pts_c.is_contiguous():
        pts_c = pts_c.contiguous()
    mask_c = pt_mask.detach()
    if mask_c.dtype != torch.uint8:
        mask_c = mask_c.to(torch.uint8)
    if not mask_c.is_contiguous():
        mask_c = mask_c.contiguous()
    dz_c = dz_grid.detach()
    if dz_c.dtype != torch.float32:
        dz_c = dz_c.to(torch.float32)
    if not dz_c.is_contiguous():
        dz_c = dz_c.contiguous()
    bsz, m_prop, _ = p_c.shape
    n_pts = pts_c.shape[1]
    c_pt = pts_c.shape[2]
    k_dz = dz_c.shape[0]
    rad_hyp = torch.empty((bsz, m_prop, k_dz, 32), device=p_c.device, dtype=torch.float32)
    rad_col = torch.empty((bsz, m_prop, 10), device=p_c.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(p_c.device).cuda_stream
    err = lib.ug_vernier_radar_features_launch(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(pts_c.data_ptr()),
        ctypes.c_void_p(mask_c.data_ptr()),
        ctypes.c_void_p(dz_c.data_ptr()),
        ctypes.c_void_p(rad_hyp.data_ptr()),
        ctypes.c_void_p(rad_col.data_ptr()),
        bsz,
        m_prop,
        n_pts,
        c_pt,
        k_dz,
        ctypes.c_void_p(stream),
    )
    if err != 0:
        raise RuntimeError(f"ug_vernier_radar_features_launch CUDA error code={err}")
    return rad_hyp, rad_col
