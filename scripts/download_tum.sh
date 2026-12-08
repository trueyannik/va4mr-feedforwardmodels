#!/usr/bin/env bash
# Download and extract TUM RGB-D sequences into data/tum_rgbd/.
#
# Usage:  scripts/download_tum.sh fr1_xyz fr1_desk ...
#         DATA_ROOT=/workspace/data/tum_rgbd scripts/download_tum.sh fr1_xyz
#
# Sequence sizes (compressed): fr1_xyz 0.45 GB, fr1_desk 0.36 GB, fr1_desk2 0.37 GB,
# fr1_room 0.83 GB, fr2_desk 1.7 GB, fr3_long_office_household 1.6 GB.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/tum_rgbd}"
BASE_URL="https://cvg.cit.tum.de/rgbd/dataset"

if [ "$#" -eq 0 ]; then
    echo "usage: $0 fr1_xyz [fr1_desk ...]" >&2
    exit 1
fi

mkdir -p "$DATA_ROOT"
for name in "$@"; do
    if [[ ! "$name" =~ ^fr([123])_(.+)$ ]]; then
        echo "expected a name like fr1_xyz, got '$name'" >&2
        exit 1
    fi
    cam="freiburg${BASH_REMATCH[1]}"
    folder="rgbd_dataset_${cam}_${BASH_REMATCH[2]}"
    if [ -f "$DATA_ROOT/$folder/groundtruth.txt" ]; then
        echo "[skip] $folder already exists"
        continue
    fi
    archive="$DATA_ROOT/$folder.tgz"
    echo "[download] $folder"
    curl -fL# --retry 3 -C - -o "$archive" "$BASE_URL/$cam/$folder.tgz"
    echo "[extract] $folder"
    tar -xzf "$archive" -C "$DATA_ROOT"
    rm "$archive"
done
echo "done: $(ls "$DATA_ROOT")"
