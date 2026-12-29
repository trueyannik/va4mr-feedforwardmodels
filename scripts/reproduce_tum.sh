#!/usr/bin/env bash
# Repeat the complete TUM experiment from scratch and compare every number with the
# committed results. Nothing in results/ is changed: all output goes to $REPRO.
#
#   bash scripts/reproduce_tum.sh manifests     # CPU: regenerate the five group lists
#   bash scripts/reproduce_tum.sh model vggt    # GPU: inference, errors, scores, cameras, reverse pass
#   bash scripts/reproduce_tum.sh model pi3
#   bash scripts/reproduce_tum.sh evaluate      # CPU: detection tables, then the comparison
#
# The two "model" steps may run at the same time. Predictions (26-32 MB per group) are
# deleted once a scenario is scored, so about 25 GB of free disk is enough.
# $EXTRA is a checkout of feature/additional-experiments (focal length spread).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
PYTHON="${PYTHON:-python3}"
REPRO="${REPRO:-/workspace/repro}"
EXTRA="${EXTRA:-/workspace/extra}"
WORKERS="${WORKERS:-8}"
SEQUENCES="fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household"
M=results/manifests
R="$REPRO/results"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$R/manifests" "$R/cameras" "$REPRO/preds"

manifest_of() { if [ "$1" = clean ]; then echo "$M/wp1_clean.jsonl"; else echo "$M/wp2_$1.jsonl"; fi; }
runs_of() { if [ "$1" = vggt ]; then echo "$R/wp3"; else echo "$R/pi3"; fi; }

wait_for_disk() {  # $1 = number of groups; 35 MB each plus 2 GB of margin
    local need=$(( $1 * 35 + 2000 ))
    while [ "$(df -Pm "$REPRO" | awk 'NR==2 {print $4}')" -lt "$need" ]; do
        echo "waiting for ${need} MB of free disk"; sleep 30
    done
}

case "$1" in
manifests)
    $PYTHON scripts/make_manifest.py --sequences $SEQUENCES --size 8 --stride 10 --step 40 --out "$R/manifests/wp1_clean.jsonl" &
    p1=$!
    $PYTHON scripts/make_scenarios.py overlap --sequences $SEQUENCES --workers 6 --out "$R/manifests/wp2_overlap.jsonl" &
    p2=$!
    $PYTHON scripts/make_scenarios.py isolated --sequences $SEQUENCES --workers 6 --out "$R/manifests/wp2_isolated.jsonl" &
    p3=$!
    wait $p1; wait $p2; wait $p3
    $PYTHON scripts/make_scenarios.py blur --bases "$R/manifests/wp1_clean.jsonl" --out "$R/manifests/wp2_blur.jsonl"
    $PYTHON scripts/make_scenarios.py distractor --bases "$R/manifests/wp1_clean.jsonl" --workers 6 --out "$R/manifests/wp2_distractor.jsonl"
    for f in wp1_clean wp2_overlap wp2_isolated wp2_blur wp2_distractor; do
        if cmp -s "$R/manifests/$f.jsonl" "$M/$f.jsonl"; then echo "IDENTICAL $f"; else echo "DIFFERENT $f"; fi
    done
    ;;
model)
    model="$2"
    # opposite order for the two models, so the two large scenarios do not share the disk
    if [ "$model" = vggt ]; then order="clean overlap isolated distractor blur"; else order="blur distractor isolated overlap clean"; fi
    out="$(runs_of "$model")"
    for sc in $order; do
        manifest="$(manifest_of "$sc")"; preds="$REPRO/preds/${model}_$sc"; dest="$out/${model}_$sc"
        if [ ! -f "$dest/scores_groups.csv" ]; then
            echo "== $(date -Is) $model $sc: inference"
            wait_for_disk "$(wc -l < "$manifest")"
            $PYTHON scripts/run_inference.py --manifest "$manifest" --model "$model" --out "$preds"
            echo "== $(date -Is) $model $sc: errors and scores"
            $PYTHON scripts/evaluate.py --manifest "$manifest" --pred-dir "$preds" --out "$dest"
            PYTHONPATH="$EXTRA/src" $PYTHON "$EXTRA/scripts/collect_cameras.py" --pred-dirs "$preds" --out "$R/cameras/parts/${model}_$sc.npz"
            cp "$preds/run.json" "$dest/run.json"
            $PYTHON scripts/compute_scores.py --manifest "$manifest" --pred-dir "$preds" --workers "$WORKERS" --out "$dest"
            rm -r "$preds"
        fi
        echo "== $(date -Is) $model $sc: reverse pass"
        $PYTHON scripts/run_order_stability.py --manifest "$manifest" --model "$model" --out "$R/stability/${model}_$sc"
    done
    ;;
evaluate)
    $PYTHON scripts/evaluate_detection.py --runs "$R/wp3" --model vggt --out "$R/wp4" > "$REPRO/eval_vggt.log"
    $PYTHON scripts/evaluate_detection.py --runs "$R/pi3" --model pi3 --out "$R/pi3/wp4" > "$REPRO/eval_pi3.log"
    $PYTHON scripts/evaluate_stability.py --runs "$R/wp3" --stability "$R/stability" --model vggt --wp4 "$R/wp4/detection.json" > "$REPRO/eval_stab_vggt.log"
    $PYTHON scripts/evaluate_stability.py --runs "$R/pi3" --stability "$R/stability" --model pi3 --wp4 "$R/pi3/wp4/detection.json" --out "$R/stability/pi3_eval" > "$REPRO/eval_stab_pi3.log"
    PYTHONPATH="$EXTRA/src" $PYTHON - "$R/cameras" <<'PY'
import sys
from pathlib import Path
from va4mr.cameras import load_cameras, save_cameras
root = Path(sys.argv[1])
for model in ("vggt", "pi3"):
    cams = {}
    for f in sorted((root / "parts").glob(f"{model}_*.npz")):
        cams.update(load_cameras(f))
    save_cameras(root / f"{model}.npz", cams)
PY
    (cd "$REPRO" && PYTHONPATH="$EXTRA/src:$EXTRA/scripts" $PYTHON "$EXTRA/scripts/evaluate_focal_spread.py") > "$REPRO/eval_focal.log"
    $PYTHON scripts/check_reproduction.py --new "$R" --reference "$REPO/results" "$EXTRA/results"
    ;;
*) echo "usage: $0 manifests | model vggt|pi3 | evaluate" >&2; exit 1 ;;
esac
