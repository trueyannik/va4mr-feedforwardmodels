#!/usr/bin/env bash
# GPU session 5: order stability. VGGT on every group twice (given order, reversed
# order); the disagreement of the two results is a training-free reliability score.
# Run on the GPU box after scripts/vast_setup.sh:
#
#   bash scripts/run_order_stability.sh
#
# Steps (stops at the first failure; re-running skips finished groups):
#   1. tests, including the real VGGT forward passes
#   2. data (skips what exists)
#   3. manifests: the committed WP1/WP2 manifests, unchanged
#   4. per scenario: two forward passes per group -> results/stability/vggt_<scenario>/
#        stability_groups.csv   stab_* scores, pose errors of both passes
#        poses.npz              poses, intrinsics and median depths of both passes
#   5. evaluation against the main run (results/wp3, results/wp4): reproduction check,
#      dev selection, held-out AUROC      -> results/stability/
#
# No predictions are stored, so 40 GB of disk is enough (data, weights, pip cache).
# Use the same GPU type as the main run (RTX 4090): the given-order pass then
# reproduces results/wp3 exactly, which step 5 checks.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"
POOL="${POOL:-fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far}"
SCENARIOS="${SCENARIOS:-distractor clean overlap isolated blur}"
M=results/manifests
OUT=results/stability

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "== $(date -Is) order stability on $(hostname), commit $(git rev-parse --short HEAD)"
git status --porcelain -- src scripts tests pyproject.toml || true

echo "== 1. tests"
VA4MR_RUN_VGGT=1 $PYTHON -m pytest -q -rs

echo "== 2. data"
scripts/download_tum.sh $SEQUENCES $POOL

echo "== 3. manifests"
for f in wp1_clean wp2_overlap wp2_isolated wp2_blur wp2_distractor; do
    [ -f "$M/$f.jsonl" ] || { echo "missing $M/$f.jsonl (committed in sessions 1-3)"; exit 1; }
done
wc -l "$M"/wp1_clean.jsonl "$M"/wp2_*.jsonl

manifest_of() {
    case "$1" in
        clean) echo "$M/wp1_clean.jsonl" ;;
        *) echo "$M/wp2_$1.jsonl" ;;
    esac
}

for sc in $SCENARIOS; do
    echo "== 4. two passes ($sc)"
    $PYTHON scripts/run_order_stability.py --manifest "$(manifest_of "$sc")" --model vggt --out "$OUT/vggt_$sc"
done

echo "== 5. evaluation"
$PYTHON scripts/evaluate_stability.py --runs results/wp3 --stability "$OUT" --model vggt

echo "== disk"
df -h . | tail -1
echo "== $(date -Is) done. Copy results/stability/ back to the laptop, then destroy the instance."
