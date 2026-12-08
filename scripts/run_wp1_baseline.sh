#!/usr/bin/env bash
# WP1 baseline: VGGT on clean TUM groups, evaluated against ground truth.
# Run on the GPU box after scripts/vast_setup.sh:
#
#   bash scripts/run_wp1_baseline.sh
#
# Steps (stops at the first failure; re-running skips finished predictions):
#   1. tests, including the real VGGT forward pass (downloads the ~5 GB checkpoint once)
#   2. manifest of clean groups              -> results/manifests/wp1_clean.jsonl
#   3. inference + evaluation in both intrinsics modes:
#        raw:         raw fr1/fr2 images, ROS default K (TUM's recommendation; default
#                     since session 1)
#        undistorted: fr1/fr2 undistorted, calibrated K
#                                            -> results/wp1_baseline/vggt_{undistorted,raw}/
#   4. side-by-side comparison of both modes
#
# Predictions (large) go to outputs/preds/ and stay on the box. results/ is small and
# meant to be copied back and committed.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"
SIZE="${SIZE:-8}"      # views per group
STRIDE="${STRIDE:-10}" # frames between views (30 fps -> 0.33 s)
STEP="${STEP:-40}"     # frames between group starts (groups share half their frames)
MANIFEST="${MANIFEST:-results/manifests/wp1_clean.jsonl}"
OUT=results/wp1_baseline

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "== $(date -Is) WP1 baseline on $(hostname), commit $(git rev-parse --short HEAD)"

echo "== 1. tests"
VA4MR_RUN_VGGT=1 $PYTHON -m pytest -q -rs

echo "== 2. manifest"
if [ -f "$MANIFEST" ]; then
    echo "using existing $MANIFEST"
else
    $PYTHON scripts/make_manifest.py --sequences $SEQUENCES \
        --size "$SIZE" --stride "$STRIDE" --step "$STEP" --out "$MANIFEST"
fi

for mode in undistorted raw; do
    flag=""
    [ "$mode" = undistorted ] && flag="--undistort"
    echo "== 3. inference ($mode)"
    $PYTHON scripts/run_inference.py --manifest "$MANIFEST" --model vggt $flag \
        --out "outputs/preds/vggt_wp1_$mode"
    echo "== 3. evaluation ($mode)"
    $PYTHON scripts/evaluate.py --manifest "$MANIFEST" --pred-dir "outputs/preds/vggt_wp1_$mode" \
        --out "$OUT/vggt_$mode"
    cp "outputs/preds/vggt_wp1_$mode/run.json" "$OUT/vggt_$mode/run.json"
done

echo "== 4. comparison (medians per sequence)"
$PYTHON scripts/compare_eval.py "$OUT/vggt_undistorted" "$OUT/vggt_raw"

echo "== $(date -Is) done. Copy results/ back to the laptop (docs/gpu_session.md, step 6)."
