#!/usr/bin/env bash
# ConfRad4D — Hardware & software environment health check (GPU / Jetson / CPU)
set -euo pipefail

echo "============================================================"
echo "[ConfRad4D] Environment & Hardware Health Check"
echo "Host: $(hostname) | Arch: $(uname -m) | OS: $(uname -s)"
echo "Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

echo -e "\n[1] Disk & Memory"
df -h . /data 2>/dev/null || df -h .
if command -v free >/dev/null 2>&1; then
  free -h
fi

echo -e "\n[2] GPU / Jetson Telemetry"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,temperature.gpu,power.limit --format=csv
  nvidia-smi topo -m 2>/dev/null || true
elif [ -f /etc/nv_tegra_release ]; then
  echo "Detected NVIDIA Jetson:"
  cat /etc/nv_tegra_release
  command -v tegrastats && echo "tegrastats: available"
  command -v trtexec && trtexec --version || true
else
  echo "No NVIDIA GPU detected (CPU/Mac orchestration node)."
fi

echo -e "\n[3] Python / PyTorch / ONNX / TensorRT"
python3 - <<'PY'
import sys, importlib
print("Python:", sys.version.split()[0])
for pkg in ["torch", "torchvision", "timm", "numpy", "scipy", "yaml", "onnx", "onnxruntime", "tensorrt", "pytest"]:
    try:
        m = importlib.import_module(pkg)
        ver = getattr(m, "__version__", "installed")
        print(f"  {pkg:14s}: {ver}")
    except Exception:
        print(f"  {pkg:14s}: NOT INSTALLED")
try:
    import torch
    print("  CUDA available:", torch.cuda.is_available(), "| Count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"    GPU {i}: {p.name} | {p.total_memory/1024**3:.1f} GiB | bf16={torch.cuda.is_bf16_supported()}")
except Exception as e:
    print("  PyTorch check error:", e)
PY

echo -e "\n[4] Dataset Symlinks / Directories"
for d in data/kradar_slim data/vod; do
  if [ -e "$d" ]; then
    echo "  [OK] $d -> $(readlink "$d" 2>/dev/null || echo 'local dir')"
  else
    echo "  [PENDING] $d (not yet linked)"
  fi
done
echo "============================================================"
