# Detecting Hidden Failures of Feed-Forward Geometry Models

VA4MR project: when do models like VGGT and π³ produce 3D reconstructions that look right but are wrong, and can we detect this without retraining them?

**Contents:** [Overview](#overview) · [Work packages](#work-packages) · [Setup](#setup) · [Data and models](#data-and-models) · [Project structure](#project-structure) · [Usage](#usage) · [Team workflow](#team-workflow) · [References](#references)

## Overview

Feed-forward geometry models such as VGGT [[1]](#references) and π³ [[2]](#references) recover camera poses, depth and 3D structure from images in a single forward pass [[3]](#references). Their predictions can look convincing even when the available views do not support a correct reconstruction.

This project investigates these hidden failure modes and asks whether they can be detected without retraining the model. We run a pretrained geometry model on short multi-view groups from a calibrated RGB-D dataset [[4]](#references), then progressively reduce view overlap, add motion blur, or insert an unrelated image.

Comparing predicted geometry with ground truth shows which conditions cause large pose or depth errors. We then design training-free reliability measures based on the model's confidence estimates and cross-view geometric consistency, and test how well they separate trustworthy reconstructions from plausible but incorrect ones.

## Work packages

| WP | Title | Goal | Status |
|----|-------|------|--------|
| WP1 | Baseline evaluation | Run a pretrained VGGT model on short RGB-D image groups and evaluate pose and depth against ground truth. | Done |
| WP2 | Controlled failure scenarios | Build multi-view challenges by varying overlap and adding motion blur or distractor images. | Done (sweep on 11 Dec; open: a small isolated-overlap set) |
| WP3 | Reliability estimation | Implement reliability scores from the model's confidence output and cross-view geometric agreement. | Done: scores for all scenarios (GPU session 3); evaluation in WP4 |
| WP4 | Failure detection evaluation | Measure how well the scores flag high-error predictions: AUROC, error–coverage curves and failure-case visualizations. | Done for VGGT (held-out AUROC 0.94) and π³ (0.85; its image-only baseline reaches 0.91). π³ has no distractor-position failure (2% vs. VGGT's 94% with the distractor first). Failure gallery pending |

Update the status column when a work package starts or finishes. The detailed roadmap, schedule and design decisions are in the [project plan](docs/project_plan.md).

## Setup

```bash
git clone git@github.com:trueyannik/va4mr-feedforwardmodels.git
cd va4mr-feedforwardmodels
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

This installs the CPU-only core (data loading, metrics, analysis). On the GPU machine, install `pip install -e ".[model,dev]"` instead, which adds PyTorch and VGGT.

Run the tests with `pytest`. They need neither a GPU nor the dataset.

> **ROS users:** if ROS is sourced in your shell, run `env -u PYTHONPATH pytest` instead. Otherwise a ROS pytest plugin is loaded and the run fails with `No module named 'yaml'`.

## Data and models

**Dataset:** TUM RGB-D benchmark [[4]](#references). Download sequences from the [TUM RGB-D download page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) and extract them into `data/tum_rgbd/`:

```
data/tum_rgbd/
└── rgbd_dataset_freiburg1_xyz/
    ├── rgb/
    ├── depth/
    ├── rgb.txt
    ├── depth.txt
    └── groundtruth.txt
```

`data/` is not tracked by git, so everyone downloads the data themselves.

**Models:** pretrained code and weights for [VGGT](https://github.com/facebookresearch/vggt) and [π³](https://github.com/yyfz/Pi3). The π³ weights are licensed for research and academic use only (see the π³ section of `docs/project_plan.md`).

## Project structure

```
├── configs/      # experiment / model configs
├── data/         # datasets (not tracked by git)
├── docs/         # documentation, incl. implementation log
├── notebooks/    # exploration notebooks
├── outputs/      # results, checkpoints, plots (not tracked by git)
├── results/      # committed result tables
├── scripts/      # entry points (evaluate, visualize, ...); report/ makes the figures and tables
├── src/va4mr/    # importable package code
└── tests/        # tests (run with `pytest`)
```

## Usage

The pipeline is **manifest → inference → evaluation**. Only inference needs a GPU.

1. Download data and define the image groups (CPU):

   ```bash
   scripts/download_tum.sh fr1_xyz
   python scripts/make_manifest.py --sequences fr1_xyz --size 8 --stride 10 \
       --out outputs/manifests/clean_fr1_xyz.jsonl
   ```

2. Check the evaluation code against known answers. The ground-truth oracle must give (near) zero error; add `--rot-deg 2 --depth-rel 0.05` to see injected noise come out as the expected error:

   ```bash
   python scripts/evaluate.py --manifest outputs/manifests/clean_fr1_xyz.jsonl --model oracle
   ```

3. Run VGGT on the GPU machine and evaluate the cached predictions:

   ```bash
   python scripts/run_inference.py --manifest outputs/manifests/clean_fr1_xyz.jsonl \
       --model vggt --out outputs/preds/vggt_clean_fr1_xyz
   python scripts/evaluate.py --manifest outputs/manifests/clean_fr1_xyz.jsonl \
       --pred-dir outputs/preds/vggt_clean_fr1_xyz
   ```

Results are written to `outputs/eval/<run>__<manifest>/`: `groups.csv` has one row per group, `views.csv` one row per view, `summary.csv` mean and median per sequence, and `eval.json` the settings and code version. Metric definitions are in the docstrings of `src/va4mr/metrics/`.

**Failure scenarios (WP2).** `scripts/make_scenarios.py` writes manifests whose groups carry a perturbation (motion blur, an inserted distractor view) or are binned by ground-truth overlap. Inference and evaluation work on them unchanged; `scenario_table.py` prints the errors per scenario level:

```bash
python scripts/make_scenarios.py overlap --sequences fr1_xyz --out outputs/manifests/overlap_fr1_xyz.jsonl
python scripts/make_scenarios.py blur --bases outputs/manifests/clean_fr1_xyz.jsonl \
    --out outputs/manifests/blur_fr1_xyz.jsonl
python scripts/evaluate.py --manifest outputs/manifests/blur_fr1_xyz.jsonl --model oracle
python scripts/scenario_table.py outputs/eval/oracle_r0_t0_d0__blur_fr1_xyz
```

The perturbation format is documented in `src/va4mr/data/perturb.py`, the sampling in `src/va4mr/data/scenarios.py`.

**Reliability scores (WP3).** `scripts/compute_scores.py` computes training-free scores from the predictions and the input images (confidence, depth vs. point map, multi-view consistency, SIFT epipolar check, classical two-view reference with the course's normalised 8-point + RANSAC, input-only baselines). It writes `scores_groups.csv` / `scores_views.csv`; write them into the evaluation folder of the same predictions so `scenario_table.py` shows errors and scores side by side:

```bash
python scripts/compute_scores.py --manifest outputs/manifests/blur_fr1_xyz.jsonl --model oracle --rot-deg 1 \
    --out outputs/eval/oracle_r0_t0_d0__blur_fr1_xyz
```

Score definitions are in `src/va4mr/scores/`; `va4mr.scores.GROUP_DIRECTIONS` says for each score whether higher or lower means more reliable.

**Failure detection (WP4).** From the error and score tables of all scenario runs (no GPU needed):

```bash
python scripts/evaluate_detection.py   # results/wp3 -> results/wp4: AUROC, AUPRC, risk-coverage per score and scenario
python scripts/plot_detection.py       # results/wp4/risk_coverage.pdf, auroc_scenarios.pdf
```

Definitions (failure labels, dev/held-out split, the dev selection of one score per family) are in the docstring of `scripts/evaluate_detection.py`.

**Comparing models.** Every script takes the model as an argument (`run_inference.py --model pi3`, `evaluate_detection.py --model pi3`). `scripts/compare_models.py` puts runs of two models on the same groups side by side, including the effect of the distractor position:

```bash
python scripts/compare_models.py vggt=results/wp3/vggt pi3=results/pi3/pi3 --wp4 vggt=results/wp4 pi3=results/pi3/wp4
```

**Additional experiments and report figures.** [docs/additional_experiments.md](docs/additional_experiments.md) lists the experiments on group size, natural blur, focal length spread, epipolar limits and number format, with the commands to repeat them. The figures and tables of the report are made by the scripts in `scripts/report/`:

```bash
python scripts/evaluate_focal_spread.py   # no GPU or images needed
python scripts/report/tables.py           # outputs/report/*.tex
```

**On a rented GPU:** [docs/gpu_session.md](docs/gpu_session.md) walks through a full session. In short: `scripts/vast_setup.sh` installs everything and downloads the data, then a run script produces the results in `results/`: `scripts/run_wp1_baseline.sh` (WP1 baseline), `scripts/run_wp2_sweep.sh` (WP2 scenarios), `scripts/run_wp3_scores.sh` (WP3 scores) or `scripts/run_pi3_sweep.sh` (π³ on all scenarios, and the comparison with VGGT).

## Team workflow

- `main` always works: only merge what ran on the robot.
- Don't commit directly to `main`. Do new work on a feature branch:

  ```bash
  git switch main && git pull              # start from an up-to-date main
  git switch -c feature/<short-name>      # create your branch
  # ... work and commit ...
  git push -u origin feature/<short-name> # then open a pull request on GitHub
  ```

- Merge a pull request only after someone else has reviewed it.
- Record what you implemented in the [implementation log](docs/implementation_log.md): what you did, decisions and why, issues, results.

## References

- **[1]** J. Wang et al., "VGGT: Visual Geometry Grounded Transformer," CVPR, 2025. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html) · [Code](https://github.com/facebookresearch/vggt)
- **[2]** Y. Wang et al., "π³: Permutation-Equivariant Visual Geometry Learning," ICLR, 2026. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/11a09e0aaa74867c6b0719c639fc09f8-Abstract-Conference.html) · [Code](https://github.com/yyfz/Pi3)
- **[3]** S. Wang et al., "DUSt3R: Geometric 3D Vision Made Easy," CVPR, 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_DUSt3R_Geometric_3D_Vision_Made_Easy_CVPR_2024_paper.html)
- **[4]** J. Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems," IROS, 2012. [Paper](https://doi.org/10.1109/IROS.2012.6385773) · [Dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
