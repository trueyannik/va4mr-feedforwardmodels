#!/usr/bin/env bash
# One-time setup of a fresh GPU instance (e.g. vast.ai PyTorch template). Run from anywhere:
#
#   bash scripts/vast_setup.sh
#   SEQUENCES="fr1_xyz fr1_desk" bash scripts/vast_setup.sh     # fewer sequences
#
# Installs system libraries, the package with the [model] extra (VGGT), and downloads
# the TUM sequences. See docs/gpu_session.md.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"

echo "== system packages"
need=()
command -v git >/dev/null || need+=(git)
command -v curl >/dev/null || need+=(curl)
command -v tmux >/dev/null || need+=(tmux)
# opencv-python (required by VGGT) needs libGL and glib, which minimal images lack
ldconfig -p 2>/dev/null | grep -q "libGL.so.1" || need+=(libgl1)
ldconfig -p 2>/dev/null | grep -q "libglib-2.0.so.0" || need+=(libglib2.0-0)
if [ "${#need[@]}" -gt 0 ]; then
    SUDO=""
    [ "$(id -u)" -ne 0 ] && SUDO="sudo"
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"
fi

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== python packages"
$PYTHON -m pip install -q --upgrade pip
$PYTHON -m pip install -q -e ".[model,dev]"
$PYTHON - <<'PY'
import cv2
import numpy
import torch
import vggt  # noqa: F401

print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), numpy {numpy.__version__}, opencv {cv2.__version__}")
assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
print(f"GPU: {torch.cuda.get_device_name()}")
PY

echo "== data"
scripts/download_tum.sh $SEQUENCES

echo "== disk"
df -h . | tail -1
echo "setup done. Next: bash scripts/run_wp1_baseline.sh"
