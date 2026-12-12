#!/usr/bin/env bash
# GPU session 4: π³ on the same groups as VGGT (all scenarios), errors, WP3 scores and
# the WP4 detection evaluation. Run on the GPU box after scripts/vast_setup.sh:
#
#   bash scripts/run_pi3_sweep.sh
#
# Steps (stops at the first failure; re-running skips finished predictions):
#   1. tests, including the real VGGT and π³ forward passes (π³: permutation equivariance)
#   2. data (skips what exists)
#   3. manifests: the committed WP1/WP2 manifests, unchanged
#   4. per scenario: π³ inference, evaluation (errors) and scores (CPU, all cores)
#                                      -> results/pi3/pi3_<scenario>/
#   5. errors and scores per scenario level
#   6. WP4 for π³ (same procedure as VGGT: dev selection, held-out numbers)
#                                      -> results/pi3/wp4/
#      ... and with VGGT's selected scores -> results/pi3/wp4_vggt_selection/
#      VGGT vs. π³: errors per level, distractor position, confidence on the distractor
#                                      -> results/pi3/compare/
#
# Predictions (about 32 MB per group) go to outputs/preds/ and stay on the box.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"
POOL="${POOL:-fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far}"
SCENARIOS="${SCENARIOS:-clean overlap isolated blur distractor}"
M=results/manifests
OUT=results/pi3

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "== $(date -Is) π³ sweep on $(hostname), commit $(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain --untracked-files=no -- src scripts pyproject.toml)" ]; then
    echo "warning: uncommitted code changes (run.json records dirty=true)"
fi

echo "== 1. tests"
VA4MR_RUN_VGGT=1 VA4MR_RUN_PI3=1 $PYTHON -m pytest -q -rs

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

done_scenarios=()
for sc in $SCENARIOS; do
    manifest="$(manifest_of "$sc")"
    if [ ! -s "$manifest" ]; then
        echo "== 4. skipping $sc: $manifest is empty"
        continue
    fi
    preds="outputs/preds/pi3_$sc"
    echo "== 4. inference ($sc)"
    $PYTHON scripts/run_inference.py --manifest "$manifest" --model pi3 --out "$preds"
    echo "== 4. evaluation ($sc)"
    $PYTHON scripts/evaluate.py --manifest "$manifest" --pred-dir "$preds" --out "$OUT/pi3_$sc"
    echo "== 4. scores ($sc)"
    $PYTHON scripts/compute_scores.py --manifest "$manifest" --pred-dir "$preds" --out "$OUT/pi3_$sc"
    cp "$preds/run.json" "$OUT/pi3_$sc/run.json"
    done_scenarios+=("$OUT/pi3_$sc")
done

echo "== 5. errors and scores per scenario level"
$PYTHON scripts/scenario_table.py "${done_scenarios[@]}"

echo "== 6. WP4 for π³, and VGGT vs. π³"
$PYTHON scripts/evaluate_detection.py --runs "$OUT" --model pi3 --out "$OUT/wp4"
$PYTHON scripts/plot_detection.py --wp4 "$OUT/wp4"
# the same scores as reported for VGGT (does the selection transfer across models?)
$PYTHON scripts/evaluate_detection.py --runs "$OUT" --model pi3 --selection-from results/wp4/detection.json \
    --out "$OUT/wp4_vggt_selection" > /dev/null
$PYTHON scripts/compare_models.py vggt=results/wp3/vggt pi3="$OUT/pi3" \
    --wp4 vggt=results/wp4 pi3="$OUT/wp4" --out "$OUT/compare"

echo "== disk"
du -sh outputs/preds/* 2>/dev/null || true
df -h . | tail -1
echo "== $(date -Is) done. Copy results/ back to the laptop (docs/gpu_session.md, step 6)."
