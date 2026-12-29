#!/usr/bin/env bash
# Download ETH3D SLAM sequences into data/eth3d_slam/<name>/ (docs/eth3d.md).
#   scripts/download_eth3d.sh sfm_garden table_3 ...
# Each sequence has two archives: _mono (images, poses, calibration) and _rgbd (depth).
set -euo pipefail
DATA_ROOT="${DATA_ROOT:-data/eth3d_slam}"
BASE_URL="https://www.eth3d.net/data/slam/datasets"
[ "$#" -gt 0 ] || { echo "usage: $0 sfm_garden [table_3 ...]" >&2; exit 1; }
mkdir -p "$DATA_ROOT"
for name in "$@"; do
    if [ -f "$DATA_ROOT/$name/groundtruth.txt" ] && [ -f "$DATA_ROOT/$name/depth.txt" ]; then
        echo "[skip] $name already exists"; continue
    fi
    for part in mono rgbd; do
        zip="$DATA_ROOT/${name}_$part.zip"
        echo "[download] ${name}_$part"
        curl -fL --retry 5 --retry-all-errors --connect-timeout 20 -sS -o "$zip" "$BASE_URL/${name}_$part.zip"
        python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$zip" "$DATA_ROOT"
        rm "$zip"
    done
done
echo "done: $(ls "$DATA_ROOT" | tr '\n' ' ')"
