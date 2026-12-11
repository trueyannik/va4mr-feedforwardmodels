#!/usr/bin/env bash
# GPU session 2: VGGT on the WP2 scenarios, plus the WP1 clean groups again with the
# updated metrics (pt_err_rel, 5 cm RTE baseline). Run on the GPU box after
# scripts/vast_setup.sh:
#
#   bash scripts/run_wp2_sweep.sh
#
# Steps (stops at the first failure; re-running skips finished manifests and predictions):
#   1. tests, including the real VGGT forward pass
#   2. data: evaluation sequences and the unrelated-distractor pool (skips what exists)
#   3. WP2 manifests, on the CPU      -> results/manifests/wp2_{overlap,blur,distractor}.jsonl
#        overlap:    groups binned by worst-pair ground-truth overlap
#        blur:       motion blur on base groups from the WP1 manifest
#        distractor: one unrelated / hard distractor view on the same base groups
#   4. inference + evaluation, raw intrinsics (the default since session 1)
#                                     -> results/wp2/vggt_{clean,overlap,blur,distractor}/
#   5. median errors per scenario level
#
# Predictions (about 26 MB per group) go to outputs/preds/ and stay on the box.
# results/ is small and meant to be copied back and committed.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"
POOL="${POOL:-fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far}"
SCENARIOS="${SCENARIOS:-clean overlap blur distractor}"
M=results/manifests
OUT=results/wp2

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "== $(date -Is) WP2 sweep on $(hostname), commit $(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain --untracked-files=no -- src scripts pyproject.toml)" ]; then
    echo "warning: uncommitted code changes (run.json records dirty=true)"
fi

echo "== 1. tests"
VA4MR_RUN_VGGT=1 $PYTHON -m pytest -q -rs

echo "== 2. data"
scripts/download_tum.sh $SEQUENCES $POOL

echo "== 3. manifests"
[ -f "$M/wp1_clean.jsonl" ] || { echo "missing $M/wp1_clean.jsonl (the committed WP1 manifest)"; exit 1; }
if [ ! -f "$M/wp2_overlap.jsonl" ]; then
    $PYTHON scripts/make_scenarios.py overlap --sequences $SEQUENCES --out "$M/wp2_overlap.jsonl"
fi
if [ ! -f "$M/wp2_blur.jsonl" ]; then
    $PYTHON scripts/make_scenarios.py blur --bases "$M/wp1_clean.jsonl" --out "$M/wp2_blur.jsonl"
fi
if [ ! -f "$M/wp2_distractor.jsonl" ]; then
    $PYTHON scripts/make_scenarios.py distractor --bases "$M/wp1_clean.jsonl" --pool $POOL \
        --out "$M/wp2_distractor.jsonl"
fi
wc -l "$M"/wp1_clean.jsonl "$M"/wp2_*.jsonl

manifest_of() {
    case "$1" in
        clean) echo "$M/wp1_clean.jsonl" ;;
        *) echo "$M/wp2_$1.jsonl" ;;
    esac
}

for sc in $SCENARIOS; do
    manifest="$(manifest_of "$sc")"
    echo "== 4. inference ($sc)"
    $PYTHON scripts/run_inference.py --manifest "$manifest" --model vggt --out "outputs/preds/vggt_wp2_$sc"
    echo "== 4. evaluation ($sc)"
    $PYTHON scripts/evaluate.py --manifest "$manifest" --pred-dir "outputs/preds/vggt_wp2_$sc" --out "$OUT/vggt_$sc"
    cp "outputs/preds/vggt_wp2_$sc/run.json" "$OUT/vggt_$sc/run.json"
done

echo "== 5. errors per scenario level"
for sc in $SCENARIOS; do
    $PYTHON scripts/scenario_table.py "$OUT/vggt_$sc"
done

echo "== disk"
du -sh outputs/preds/* 2>/dev/null || true
df -h . | tail -1
echo "== $(date -Is) done. Copy results/ back to the laptop (docs/gpu_session.md, step 6)."
