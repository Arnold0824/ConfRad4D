# ConfRad4D: Reliability-Gated, Drift-Resilient, and Conformally Calibrated Zero-LiDAR 4D Radar–Camera Fusion for 3D Object Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Zero-LiDAR](https://img.shields.io/badge/LiDAR-Zero%20Input%20%26%20Zero%20Supervision-1F6FEB)]()
[![Weights](https://img.shields.io/badge/Pretrained%20Weights-Release%20Upon%20Acceptance-orange)](#release-status)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **ConfRad4D**:

> **ConfRad4D: Reliability-Gated, Drift-Resilient, and Conformally Calibrated Zero-LiDAR 4D Radar–Camera Fusion for 3D Object Detection**  
> Runlin Li, Mingxu Yin, Qin Peng, Qiang Wen, Xiaofang Wang

---

## Release Status

- **Source Code & Configurations (Available Now):** Complete PyTorch architecture (`PRUGE`, Factorized Online $\mathrm{SO}(3)$ Self-Calibration, `RGC-Fusion` with $7\times 7$ Spatial Patch Gate and Raw Blackout Guard, Single-Pass & Two-Step Uncertainty-Guided Elevation Refiners, Anisotropic Conformal Spatial Error Envelopes), custom CUDA refiner kernel, training/evaluation/stress-testing scripts, ONNX/TensorRT export pipeline, zero-GPU unit tests, and all YAML configurations under [`configs/`](configs/).
- **Pretrained Model Weights (Held Until Acceptance):** Model checkpoints (`.pt` / `.onnx` / `.engine`) are **not** included in this repository during peer review and will be publicly released upon paper acceptance.

---

## Overview

ConfRad4D addresses five coupled physical and statistical bottlenecks in strictly zero-LiDAR 4D imaging radar–camera 3D object detection (no LiDAR input at inference, no LiDAR depth supervision during training):

1. **Physics-Guided 4D Radar Encoder (`PRUGE`, [`src/models/pruge.py`](src/models/pruge.py)):** Injects spherical polar geometry, inverse-variance precision pooling, and vertical pillar elevation statistics to suppress multipath clutter and estimate a spatial radar reliability field.
2. **Factorized Online $\mathrm{SO}(3)$ Self-Calibration ([`src/models/rgc_fusion.py`](src/models/rgc_fusion.py)):** Performs targetless coarse-to-fine pitch–yaw–roll alignment directly on sparse top radar pillars and camera features in strict FP32.
3. **Reliability-Gated Cross-Modal Fusion (`RGC-Fusion`, [`src/models/rgc_fusion.py`](src/models/rgc_fusion.py), [`src/models/camera_branch.py`](src/models/camera_branch.py)):** Combines no-reference visual quality estimation, radar-anchored 48-bin probabilistic depth lifting, a $7\times 7$ spatial patch reliability gate, and a pre-BN raw blackout guard for certified radar-only fallback.
4. **Uncertainty-Guided Elevation Refiner ([`src/models/z_refiner.py`](src/models/z_refiner.py), [`src/models/z_refiner_v2.py`](src/models/z_refiner_v2.py), [`src/ops/ug_vernier_cuda.cu`](src/ops/ug_vernier_cuda.cu)):** Shift-equivariant vertical caliper fusing continuous raw radar Gaussian surface evidence and calibrated perspective visual cues (available in single-pass 0.371 M and two-step iterative 0.741 M profiles, plus a custom CUDA kernel averaging 1.05 ms on a 20 W Jetson Orin NX).
5. **Anisotropic Conformal Spatial Error Envelopes ([`src/uncertainty/conformal.py`](src/uncertainty/conformal.py)):** Sequence-disjoint variance-stabilized split conformal calibration (`C-SEB`) and delayed-feedback online adaptive tracking (`Online-C-SEB`) providing finite-sample $(1-\alpha)$ joint 3D safety bounds in meters.

---

## Benchmark Highlights

### View-of-Delft (VoD) Official Blinded Test Server (2,247 Hidden Frames)

All three zero-LiDAR ConfRad4D profiles swept the top three places on TU Delft's active View-of-Delft detection leaderboard without LiDAR input or supervision:

| Model Profile | Sensors | Params | Entire Area mAP (%) | Driving Corridor mAP (%) | Config |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **ConfRad4D-RadarOnly** | Pure 4D Radar | 4.28 M | 52.33 | 78.33 | [`configs/vod_confrad4d_radaronly.yaml`](configs/vod_confrad4d_radaronly.yaml) |
| **ConfRad4D-Tiny** | 4D Radar + Cam. | 33.51 M | **62.24** | 84.74 | [`configs/vod_confrad4d_tiny.yaml`](configs/vod_confrad4d_tiny.yaml) |
| **ConfRad4D-Base** | 4D Radar + Cam. | 93.69 M | 61.28 | **85.50** | [`configs/vod_v22_cnxb_clip384.yaml`](configs/vod_v22_cnxb_clip384.yaml) |

### Robustness, Conformal Calibration, and Edge Deployment

- **Multi-Degree Mounting Drift:** Under $3^\circ$ yaw + pitch drift on VoD, `ConfRad4D-Robust` ([`configs/vod_v18c_so3_factorized_v2_cnxt.yaml`](configs/vod_v18c_so3_factorized_v2_cnxt.yaml)) retains **93.0%** of clean accuracy (and **95.9%** on sequence-disjoint K-Radar via [`configs/kradar_v18c_so3_factorized_v2_cnxt.yaml`](configs/kradar_v18c_so3_factorized_v2_cnxt.yaml)), whereas uncalibrated fusion collapses by over 54 percentage points.
- **Partial Occlusion & Blackout:** On K-Radar under 50% block camera occlusion, the $7\times 7$ spatial patch gate removes a 21-point occlusion trough, and the raw blackout guard locks $g_r = 1.0$ and $0.0^\circ$ rotation at 100% camera outage.
- **Anisotropic Conformal Envelopes:** Maintains target **95%** joint 3D coverage across weather shifts with **2.45–3.50×** tighter 3D volumes than isotropic conformal baselines.
- **Real-Time & Embedded Latency:** **27.3–65.6 FPS** pure-GPU neural inference (batch size 1, BF16 on A100); **6.07 FPS** static FP16 TensorRT CUDA-Graph Stage-1 execution (68 MB engine) plus **1.05 ms** custom CUDA single-pass refiner kernel on a **20 W NVIDIA Jetson Orin NX 8 GB**.

---

## Repository Structure

```text
ConfRad4D/
├── configs/                                     # Complete YAML configurations for all VoD & K-Radar profiles
│   ├── vod_confrad4d_radaronly.yaml             # ConfRad4D-RadarOnly (PRUGE stride-1, 4.28 M)
│   ├── vod_confrad4d_tiny.yaml                  # ConfRad4D-Tiny (ConvNeXt-Tiny Stage-1 + Single-Pass Refiner)
│   ├── vod_v18c_so3_factorized_v2_cnxt.yaml     # ConfRad4D-Robust (VoD, Factorized SO(3) v2 + Patch Gate + Blackout Guard)
│   ├── vod_v22_cnxb_clip384.yaml                # ConfRad4D-Base (ConvNeXt-Base CLIP-384 + Two-Step Refiner)
│   ├── vod_v23_cnxs_384_so3_fact.yaml           # ConvNeXt-Small IN22k-384 + Factorized SO(3)
│   ├── vod_confrad4d.yaml                       # VoD ResNet-34 controlled comparison & Jetson edge profile
│   ├── kradar_v18c_so3_factorized_v2_cnxt.yaml  # ConfRad4D-Robust (K-Radar sequence-disjoint & stress hardened)
│   ├── kradar_confrad4d_official_cnxt.yaml      # ConfRad4D (K-Radar official 58-sequence split, ConvNeXt-Tiny)
│   └── kradar_confrad4d.yaml                    # K-Radar ResNet-34 baseline profile
├── data/
│   └── README.md                                # Dataset preparation & directory layout (VoD & K-Radar Slim)
├── src/
│   ├── datasets/                                # VoD & K-Radar Slim dataloaders and Numba pillarization
│   ├── models/                                  # PRUGE, CameraBranch, RGC-Fusion, SO(3) Calib, Heads, Elevation Refiners
│   ├── ops/                                     # Custom CUDA kernel for single-pass radar Gaussian surface refiner
│   ├── uncertainty/                             # Stratified Anisotropic C-SEB & Online-C-SEB conformal wrappers
│   ├── evaluation/                              # K-Radar 7-weather R11/R40 & VoD KITTI-format evaluators
│   └── deploy/                                  # Static opset-17 ONNX exporter & numerical parity verifier
├── scripts/                                     # Training, Stage-2 refiner, stress evaluation, conformal, export & profiling
│   └── official_vod_eval/                       # Unmodified KITTI/VoD R11 & R40 evaluation routines
├── tests/                                       # Zero-GPU unit tests (leakage, geometry, conformal, full forward/backward)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

## Installation

```bash
conda create -n confrad4d python=3.10 -y
conda activate confrad4d

# Install PyTorch matching your CUDA toolkit, then project dependencies:
pip install -r requirements.txt

# Optional (for static ONNX export & TensorRT deployment verification):
pip install onnx onnxruntime
```

Check your hardware environment and dataset symlinks:

```bash
bash scripts/00_check_env.sh
```

Run the zero-GPU unit tests (works without datasets or GPUs):

```bash
pytest -v
```

---

## Dataset Preparation

ConfRad4D uses two public 4D imaging radar–camera benchmarks without LiDAR:

1. **View-of-Delft (VoD):** Register and download from [intelligent-vehicles.org/datasets/view-of-delft](https://intelligent-vehicles.org/datasets/view-of-delft/) and link into `data/vod/`.
2. **K-Radar (Slim 4D Radar PC + Front Camera):** Follow the official [K-Radar dataset documentation](https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md) and link into `data/kradar_slim/`.

See [`data/README.md`](data/README.md) for the exact folder hierarchy and verification commands (`scripts/01_verify_kradar_slim.py`, `scripts/02_verify_vod_layout.py`).

---

## Training & Evaluation

### 1. Stage-1 Training

All supported architectures (`pointpillars_4dr`, `centerpoint_4dr`, `pruge_4dr`, `bevfusion_rc`, `rcfusion_rep`, `lxl_rep`, `confrad4d`) share a unified entry point:

```bash
# ConfRad4D-RadarOnly (VoD, Pure 4D Radar, 4.28 M)
python scripts/train.py \
  --config configs/vod_confrad4d_radaronly.yaml \
  --arch pruge_4dr \
  --exp-name vod_confrad4d_radaronly \
  --ema-decay 0.992

# ConfRad4D-Tiny Stage-1 (VoD, ConvNeXt-Tiny)
python scripts/train.py \
  --config configs/vod_confrad4d_tiny.yaml \
  --arch confrad4d \
  --exp-name vod_confrad4d_tiny_s1

# ConfRad4D-Robust Stage-1 (VoD, Factorized Online SO(3) v2 + 7x7 Patch Gate + Blackout Guard)
python scripts/train.py \
  --config configs/vod_v18c_so3_factorized_v2_cnxt.yaml \
  --arch confrad4d \
  --exp-name vod_confrad4d_robust_s1

# ConfRad4D-Base Stage-1 (VoD, ConvNeXt-Base CLIP-384)
python scripts/train.py \
  --config configs/vod_v22_cnxb_clip384.yaml \
  --arch confrad4d \
  --exp-name vod_confrad4d_base_s1 \
  --backbone-lr-mult 0.12 \
  --ema-decay 0.992

# ConfRad4D-Robust (K-Radar strict sequence-disjoint split)
python scripts/train.py \
  --config configs/kradar_v18c_so3_factorized_v2_cnxt.yaml \
  --arch confrad4d \
  --train-split seq_train --val-split seq_cal \
  --exp-name kradar_confrad4d_robust
```

Multi-GPU DDP training uses standard `torchrun --nproc_per_node=<N> scripts/train.py ...`.

### 2. Stage-2 Uncertainty-Guided Elevation Refiner

```bash
# Single-Pass Refiner (0.371 M; used by ConfRad4D-Tiny and ConfRad4D-Robust)
python scripts/train_z_refiner.py \
  --stage1-ckpt outputs/vod_confrad4d_tiny_s1/best.pt \
  --exp-name vod_confrad4d_tiny_s2

# Two-Step Iterative Refiner (0.741 M; used by ConfRad4D-Base)
python scripts/train_z_refiner_v2.py \
  --stage1-ckpt outputs/vod_confrad4d_base_s1/best.pt \
  --exp-name vod_confrad4d_base_s2
```

### 3. Official Evaluation, Stress Tests, and Conformal Envelopes

```bash
# Official TU Delft VoD R11 & R40 evaluation (clean or extrinsic drift)
python scripts/eval_stage2_official.py \
  --out-dir outputs/vod_eval \
  --tag-out vod_base_official \
  --spec "confrad4d_base|s2v2|outputs/vod_confrad4d_base_s2/best_refiner.pt|clean,yaw_pitch_3deg:3|true"

# K-Radar R11/R40 & spatial patch-gate occlusion evaluation
python scripts/run_kradar_clean_r11_r40.py \
  --checkpoint outputs/kradar_confrad4d_robust/best.pt \
  --tag kr_robust --split seq_test --stride 2 \
  --scenarios "clean,cam_occ_25,cam_occ_50,cam_occ_75,cam_occ_100" \
  --out-dir outputs/kradar_eval

# Zero-GPU Anisotropic Conformal 3D Spatial Error Envelopes (C-SEB & Online-C-SEB)
python scripts/run_conformal_0gpu.py \
  --npz outputs/matched_predictions.npz \
  --out-dir outputs/conformal_eval
```

### 4. ONNX / TensorRT Export & Custom CUDA Refiner Micro-Benchmark

```bash
# Static opset-17 ONNX export + CPU numerical parity check
python scripts/export_onnx_jetson.py \
  --checkpoint outputs/vod_r34/best.pt \
  --out-onnx outputs/confrad4d_r34_static.onnx

# Custom CUDA single-pass refiner parity & latency benchmark
python scripts/bench_ug_vernier_cuda.py

# Standalone Jetson Orin NX CUDA micro-benchmark (sm_87)
nvcc -O3 -arch=sm_87 scripts/bench_ug_vernier_jetson.cu -o bench_ug_vernier_jetson && ./bench_ug_vernier_jetson
```

---

## Citation

If you find ConfRad4D useful in your research, please cite:

```bibtex
@article{li2026confrad4d,
  title   = {ConfRad4D: Reliability-Gated, Drift-Resilient, and Conformally Calibrated Zero-LiDAR 4D Radar--Camera Fusion for 3D Object Detection},
  author  = {Li, Runlin and Yin, Mingxu and Peng, Qin and Wen, Qiang and Wang, Xiaofang},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Under review}
}
```

---

## Acknowledgements

We gratefully acknowledge the authors of [View-of-Delft (VoD)](https://intelligent-vehicles.org/datasets/view-of-delft/), [K-Radar](https://github.com/kaist-avelab/K-Radar), and [`kitti-object-eval-python`](https://github.com/traveller59/kitti-object-eval-python) for providing the public datasets and official evaluation utilities.
