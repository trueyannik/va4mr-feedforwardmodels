#!/usr/bin/env bash
# One-time setup of a fresh GPU instance (e.g. vast.ai PyTorch template). Run from anywhere:
#
#   bash scripts/vast_setup.sh
#   SEQUENCES="fr1_xyz fr1_desk" bash scripts/vast_setup.sh     # fewer sequences
#
# Installs system libraries, the package with the [model] extra (VGGT) and π³ (a clone
# at a fixed commit, see below), and downloads the TUM sequences: the six evaluation
# sequences and the three small fr3 scenes used as unrelated distractors in WP2
# (6.5 GB in total). See docs/gpu_session.md.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household \
fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far}"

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

echo "== pi3 (cloned at a fixed commit, put on the Python path)"
PI3_COMMIT=a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
[ -d third_party/Pi3 ] || git clone -q https://github.com/yyfz/Pi3.git third_party/Pi3
git -C third_party/Pi3 fetch -q origin && git -C third_party/Pi3 checkout -q "$PI3_COMMIT"
SITE=$($PYTHON -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$(pwd)/third_party/Pi3" > "$SITE/va4mr_pi3.pth"

$PYTHON - <<'PY'
import cv2
import numpy
import torch
import vggt  # noqa: F401
from pi3.models.pi3 import Pi3  # noqa: F401

print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), numpy {numpy.__version__}, opencv {cv2.__version__}")
assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
print(f"GPU: {torch.cuda.get_device_name()}")
PY

echo "== data"
scripts/download_tum.sh $SEQUENCES

echo "== disk"
df -h . | tail -1
echo "setup done. Next: the session's run script from docs/gpu_session.md, e.g. bash scripts/run_pi3_sweep.sh"
