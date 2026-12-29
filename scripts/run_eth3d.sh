#!/usr/bin/env bash
# The TUM experiment on eight ETH3D SLAM sequences, with all choices fixed on TUM.
# docs/eth3d.md documents every difference to the TUM run.
#
#   bash scripts/run_eth3d.sh manifests      # CPU: group lists (clean, blur, distractor)
#   bash scripts/run_eth3d.sh model vggt     # GPU: inference, errors, scores, cameras, reverse pass
#   bash scripts/run_eth3d.sh model pi3
#   bash scripts/run_eth3d.sh evaluate       # CPU: AUROC with the scores selected on TUM
#
# Predictions are deleted once a scenario is scored.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
DATA="${DATA:-data/eth3d_slam}"
PREDS="${PREDS:-outputs/preds}"
WORKERS="${WORKERS:-8}"
OUT="${OUT:-results/eth3d}"
SFM="sfm_garden sfm_bench sfm_house_loop sfm_lab_room_1"  # 13.6 images/s, outdoors and lab
HALL="desk_3 table_3 sofa_1 plant_scene_1"                # 27.1 images/s, motion-capture hall
OUTDOOR="sfm_garden sfm_bench sfm_house_loop"
M="$OUT/manifests"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$M" "$PREDS"

case "$1" in
manifests)
    # 0.37 s between images in both cases (TUM: 0.33 s); groups share half of their images, as on TUM
    $PYTHON scripts/make_manifest.py --data-root "$DATA" --sequences $HALL --size 8 --stride 10 --step 40 --out "$M/clean_hall.jsonl" & p1=$!
    $PYTHON scripts/make_manifest.py --data-root "$DATA" --sequences $SFM --size 8 --stride 5 --step 20 --out "$M/clean_sfm.jsonl" & p2=$!
    wait $p1; wait $p2
    cat "$M/clean_hall.jsonl" "$M/clean_sfm.jsonl" > "$M/clean.jsonl"
    # 5, 15, 30, 50 px of a 640 px wide TUM image, scaled to the ETH3D width of 739 px
    LENGTHS="$($PYTHON -c 'print(*[round(b * 739 / 640, 4) for b in (5, 15, 30, 50)])')"
    $PYTHON scripts/make_scenarios.py blur --data-root "$DATA" --bases "$M/clean.jsonl" --lengths $LENGTHS --out "$M/blur.jsonl"
    # unrelated images: outdoors for the hall, the hall for the outdoor and lab sequences
    $PYTHON scripts/make_scenarios.py distractor --data-root "$DATA" --bases "$M/clean_hall.jsonl" --pool $OUTDOOR --workers 4 --out "$M/distractor_hall.jsonl" & p1=$!
    $PYTHON scripts/make_scenarios.py distractor --data-root "$DATA" --bases "$M/clean_sfm.jsonl" --pool $HALL --workers 4 --out "$M/distractor_sfm.jsonl" & p2=$!
    wait $p1; wait $p2
    # the depth has holes: drop same-scene images that do overlap (docs/eth3d.md, section 4)
    $PYTHON scripts/check_added_images.py --data-root "$DATA" --manifests "$M/distractor_hall.jsonl" "$M/distractor_sfm.jsonl" \
        --max-filled 0.1 --drop-sequences sfm_bench --workers "$WORKERS" --out "$M/distractor.jsonl" --table "$M/added_image_check.csv"
    wc -l "$M"/{clean,blur,distractor}.jsonl
    ;;
model)
    model="$2"
    if [ "$model" = vggt ]; then order="clean distractor blur"; else order="blur distractor clean"; fi
    for sc in $order; do
        manifest="$M/$sc.jsonl"; preds="$PREDS/eth3d_${model}_$sc"; dest="$OUT/${model}_$sc"
        if [ ! -f "$dest/scores_groups.csv" ]; then
            need=$(( $(wc -l < "$manifest") * 35 + 2000 ))
            while [ "$(df -Pm "$PREDS" | awk 'NR==2 {print $4}')" -lt "$need" ]; do echo "waiting for $need MB of free disk"; sleep 30; done
            echo "== $(date -Is) $model $sc: inference"
            $PYTHON scripts/run_inference.py --data-root "$DATA" --manifest "$manifest" --model "$model" --out "$preds"
            echo "== $(date -Is) $model $sc: errors and scores"
            $PYTHON scripts/evaluate.py --data-root "$DATA" --manifest "$manifest" --pred-dir "$preds" --out "$dest"
            $PYTHON scripts/collect_cameras.py --pred-dirs "$preds" --out "$OUT/cameras/${model}_$sc.npz"
            cp "$preds/run.json" "$dest/run.json"
            $PYTHON scripts/compute_scores.py --data-root "$DATA" --manifest "$manifest" --pred-dir "$preds" --workers "$WORKERS" --out "$dest"
            rm -r "$preds"
        fi
        echo "== $(date -Is) $model $sc: reverse pass"
        $PYTHON scripts/run_order_stability.py --data-root "$DATA" --manifest "$manifest" --model "$model" --out "$OUT/stability/${model}_$sc"
    done
    ;;
evaluate)
    for model in vggt pi3; do
        $PYTHON -c "
from pathlib import Path
from va4mr.cameras import load_cameras, save_cameras
cams = {}
for sc in ('clean', 'blur', 'distractor'):
    cams.update(load_cameras(f'$OUT/cameras/${model}_{sc}.npz'))
save_cameras('$OUT/cameras/$model.npz', cams)"
        $PYTHON scripts/evaluate_transfer.py --model "$model" --runs "$OUT" --stability "$OUT/stability" \
            --cameras "$OUT/cameras/$model.npz" --subset outdoor_lab=sfm_ --out "$OUT/eval_$model"
        # for comparison: the held-out TUM sequences with the same three scenarios
        if [ "$model" = vggt ]; then runs=results/wp3; else runs=results/pi3; fi
        $PYTHON scripts/evaluate_transfer.py --model "$model" --runs "$runs" --cameras "results/cameras/$model.npz" \
            --scenarios clean blur distractor --out "$OUT/tum_same_scenarios_$model"
        # are the true poses right? clean groups, matches against the true and the predicted cameras
        $PYTHON scripts/check_true_poses.py --data-root "$DATA" --model "$model" --manifest "$M/clean.jsonl" --cameras "$OUT/cameras/${model}_clean.npz" \
            --groups "$OUT/${model}_clean/groups.csv" --workers "$WORKERS" --out "$OUT/true_poses_$model.csv"
    done
    ;;
*) echo "usage: $0 manifests | model vggt|pi3 | evaluate" >&2; exit 1 ;;
esac
