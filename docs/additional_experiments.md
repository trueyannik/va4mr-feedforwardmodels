# Additional experiments

Experiments that complement the main run (WP1 to WP4), and the scripts behind the figures and tables of the report. Labels, held-out split and bootstrap are those of WP4: a group fails if its AUC@30 is below 0.7, and the held-out sequences are fr1_desk2, fr1_room, fr2_desk and fr3_long_office_household.

All commands are run from the root of the repository, after the [setup](../README.md#setup). Every script explains its method and output in its docstring (`--help`).

| Question | Script | Results | GPU | TUM images |
|---|---|---|---|---|
| [Do more images prevent the failures?](#1-group-size) | `run_group_size.py` | `results/group_size/` | yes | yes |
| [Does the blur in the original images matter?](#2-natural-motion-blur) | `check_natural_blur.py` | `results/natural_blur/` | no | yes |
| [Do inconsistent focal lengths reveal a failure?](#3-focal-length-spread) | `evaluate_focal_spread.py` | `results/focal_spread/` | no | no |
| [Why count matches below 1 px?](#4-summary-of-the-epipolar-distances) | `compare_epipolar_summaries.py` | `results/epipolar_summaries/` | no | yes |
| [Does the number format matter?](#5-rerun-in-float32) | `rerun_float32.py` | `results/float32_rerun/` | yes | yes |

The TUM sequences are downloaded with

```bash
scripts/download_tum.sh fr1_xyz fr1_desk fr1_desk2 fr1_room fr2_desk fr3_long_office_household \
    fr3_cabinet fr3_structure_texture_far fr3_nostructure_texture_far
```

"GPU" means CUDA or the GPU of a Mac (MPS). The scripts overwrite the committed results by default, so `git diff results/` shows whether a repeated run gives the same numbers. `--out` writes somewhere else.

## 1. Group size

The 52 base groups of the blur and distractor scenarios are repeated with 4, 8, 16 and 32 images of the scene. The time span stays the same (70 to 78 frames), only the density changes. There is always one distractor. Errors are measured on the same four images for every size.

```bash
python scripts/run_group_size.py --summary                          # tables from the committed runs
python scripts/run_group_size.py --out outputs/group_size --check   # one large group per model
python scripts/run_group_size.py --out outputs/group_size           # all 1,840 runs, several hours
```

Failed groups with 4 / 8 / 16 / 32 images:

| Condition | Groups | VGGT | π³ |
|---|---|---|---|
| No change | 52 | 5 / 1 / 1 / 1 | 6 / 3 / 3 / 4 |
| Unrelated image first | 52 | 47 / 46 / 44 / 44 | 3 / 2 / 3 / 3 |
| Unrelated image in the middle | 52 | 5 / 1 / 1 / 1 | 3 / 2 / 3 / 3 |
| Same-room image first | 22 | 13 / 11 / 12 / 11 | 4 / 3 / 4 / 4 |
| 30 px blur, all images | 52 | 20 / 13 / 14 / 10 | 13 / 8 / 6 / 6 |

- More images do not prevent VGGT's failure with an unrelated image in first position.
- With blur, more images help. Most of the gain comes between 4 and 8 images.
- The runs used float32 on an Apple M2 Pro. With 8 images, the labels agree with the main run in 228 of 230 groups (VGGT) and 230 of 230 (π³).

## 2. Natural motion blur

The TUM sequences are filmed by hand, so the original images already contain some blur. It is estimated from the true camera motion and an assumed exposure time of 1/30 s, which gives an upper limit. The main results are then repeated without the groups with the most natural blur.

```bash
python scripts/check_natural_blur.py     # a few minutes
```

- Without the quarter with the most blur (above 9.8 px), VGGT still fails in 31 of 33 groups with an unrelated image first and in 0 of 33 with the same image in the middle.
- The epipolar check reaches an AUROC of 0.96 on these groups, against 0.91 for the image-only baseline.
- Fast motion also means low overlap, so this check cannot separate the two effects.

## 3. Focal length spread

The images of a scene come from one camera with a fixed focal length, so the predicted focal lengths of a group should be equal. The score is their coefficient of variation without the image that deviates most from the median (`src/va4mr/scores/focal.py`). It needs no feature matches and no calibration.

```bash
python scripts/evaluate_focal_spread.py     # under a minute
```

AUROC on the held-out sequences:

| Score | VGGT, all | VGGT, distractor | VGGT, blur | π³, all |
|---|---|---|---|---|
| Focal length spread | 0.92 | 0.86 | 0.93 | 0.80 |
| Coefficient of variation, all images | 0.91 | 0.76 | 0.93 | 0.81 |
| Epipolar check | 0.92 | 0.96 | 0.87 | 0.85 |
| Images only (baseline) | 0.86 | 0.68 | 0.90 | 0.91 |

- For VGGT, the score is as good as the epipolar check over all groups. It is better with blur and worse with distractors.
- Leaving out one image mainly helps with distractors. The rule covers one distractor per group.
- π³ does not predict focal lengths. They are fitted to its points, and the score stays below the baseline.

The script starts from the predicted cameras in `results/cameras/`. To compute these again on a GPU ([gpu_session.md](gpu_session.md), steps 1 to 3):

```bash
for m in wp1_clean wp2_overlap wp2_isolated wp2_blur wp2_distractor; do
    python scripts/run_inference.py --manifest results/manifests/$m.jsonl --model vggt --out outputs/preds/vggt_$m
done
python scripts/collect_cameras.py --pred-dirs outputs/preds/vggt_* --out results/cameras/vggt.npz
```

and the same with `pi3` in place of `vggt`.

## 4. Summary of the epipolar distances

The epipolar check counts the share of matches within 1 px. Other limits, the median, the mean and the root mean square of the same distances are compared for VGGT.

```bash
python scripts/compare_epipolar_summaries.py     # about 5 minutes on 4 cores
```

| Summary | AUROC, development | AUROC, held-out |
|---|---|---|
| Share below 1 px (used) | 0.95 | 0.92 |
| Share below 3 px | 0.93 | 0.88 |
| Share below 10 px | 0.69 | 0.70 |
| Median | 0.94 | 0.90 |
| Mean | 0.62 | 0.69 |
| Root mean square | 0.47 | 0.63 |

The mean does not work because it is dominated by wrong matches. In the clean groups of fr1_desk, about 20% of the matches are more than 10 px off even with the true cameras (`true_cameras.csv`).

## 5. Rerun in float32

The main run used bf16 in the transformer on an RTX 4090. All 131 fr1_desk groups were repeated with VGGT in float32 on an Apple M2 Pro.

```bash
python scripts/rerun_float32.py     # about 25 minutes, 3 GB in outputs/preds/
```

All 131 groups get the same label, and the AUC@30 differs by at most 0.03. The predictions of this rerun are the ones shown in the failure-case figures.

## Figures and tables of the report

The scripts in `scripts/report/` write to `outputs/report/`. The first four need only the committed results. The last two need the TUM images and the predictions of `rerun_float32.py` (`--groups examples` is enough).

| Script | Content |
|---|---|
| `tables.py` | detection results, supplementary tables |
| `fig_failure_rates.py` | failure rate per scenario |
| `fig_risk_coverage.py` | error-coverage curves |
| `fig_group_size.py` | figure and table on the group size |
| `fig_failure_cases.py` | cover, hidden failure, further failure cases |
| `fig_epipolar.py` | illustration of the epipolar check |

```bash
for s in tables fig_failure_rates fig_risk_coverage fig_group_size fig_failure_cases fig_epipolar; do
    python scripts/report/$s.py
done
```
