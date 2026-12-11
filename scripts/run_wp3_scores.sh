#!/usr/bin/env bash
# GPU session 3: VGGT predictions for all scenarios, then errors *and* WP3 reliability
# scores from the same predictions. Run on the GPU box after scripts/vast_setup.sh:
#
#   bash scripts/run_wp3_scores.sh
#
# Steps (stops at the first failure; re-running skips finished manifests and predictions):
#   1. tests, including the real VGGT forward passes
#   2. data (skips what exists)
#   3. manifests: reuses the committed WP1/WP2 manifests; builds the new isolated-overlap
#      set if missing                  -> results/manifests/wp2_isolated.jsonl
#   4. per scenario: inference, evaluation (errors) and scores (CPU, all cores)
#                                      -> results/wp3/vggt_<scenario>/
#        groups.csv / views.csv              errors, as in session 2
#        scores_groups.csv / scores_views.csv reliability scores
#   5. errors and scores per scenario level
#
# Predictions (about 26 MB per group) go to outputs/preds/ and stay on the box.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household}"
POOL="${POOL:-fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far}"
SCENARIOS="${SCENARIOS:-clean overlap isolated blur distractor}"
M=results/manifests
OUT=results/wp3

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "== $(date -Is) WP3 scores on $(hostname), commit $(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain --untracked-files=no -- src scripts pyproject.toml)" ]; then
    echo "warning: uncommitted code changes (run.json records dirty=true)"
fi

echo "== 1. tests"
VA4MR_RUN_VGGT=1 $PYTHON -m pytest -q -rs

echo "== 2. data"
scripts/download_tum.sh $SEQUENCES $POOL

echo "== 3. manifests"
for f in wp1_clean wp2_overlap wp2_blur wp2_distractor; do
    [ -f "$M/$f.jsonl" ] || { echo "missing $M/$f.jsonl (committed in sessions 1-2)"; exit 1; }
done
if [ ! -f "$M/wp2_isolated.jsonl" ]; then
    $PYTHON scripts/make_scenarios.py isolated --sequences $SEQUENCES --out "$M/wp2_isolated.jsonl"
fi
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
    preds="outputs/preds/vggt_s3_$sc"
    echo "== 4. inference ($sc)"
    $PYTHON scripts/run_inference.py --manifest "$manifest" --model vggt --out "$preds"
    echo "== 4. evaluation ($sc)"
    $PYTHON scripts/evaluate.py --manifest "$manifest" --pred-dir "$preds" --out "$OUT/vggt_$sc"
    echo "== 4. scores ($sc)"
    $PYTHON scripts/compute_scores.py --manifest "$manifest" --pred-dir "$preds" --out "$OUT/vggt_$sc"
    cp "$preds/run.json" "$OUT/vggt_$sc/run.json"
    done_scenarios+=("$OUT/vggt_$sc")
done

echo "== 5. errors and scores per scenario level"
$PYTHON scripts/scenario_table.py "${done_scenarios[@]}"

echo "== disk"
du -sh outputs/preds/* 2>/dev/null || true
df -h . | tail -1
echo "== $(date -Is) done. Copy results/ back to the laptop (docs/gpu_session.md, step 6)."
