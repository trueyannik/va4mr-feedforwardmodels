# Implementation Log

What was implemented, why, what went wrong, and what comes next.
Newest entries go at the top.

<!--
Entry template (copy above the latest entry):

## YYYY-MM-DD – Short title

**Done**
-

**Decisions**
- Decision – reason

**Issues / open questions**
-

**Results**
- Metric / observation (link to outputs/ or plots if relevant)

**Next**
-
-->

## 2026-12-08 – GPU session 1 prepared

**Done**
- `scripts/vast_setup.sh`: one-time setup of a vast.ai instance (system libraries, `.[model,dev]`, GPU check, data download).
- `scripts/run_wp1_baseline.sh`: tests (incl. the real VGGT forward pass) → manifest → inference + evaluation in both intrinsics modes → comparison. Everything is logged to `results/wp1_baseline/session.log`.
- `scripts/compare_eval.py`: runs side by side, one table per metric.
- `evaluate.py` also writes `summary.csv` (mean and median per sequence and overall).
- New real-data VGGT test (`test_vggt_on_fr1_xyz`) with loose bounds that catch convention bugs.
- [GPU session guide](gpu_session.md): renting, setup, run, checks, copying results back, troubleshooting.

**Decisions**
- Intrinsics: TUM recommends raw images with the ROS default K (fx = fy = 525) for fr1/fr2, because undistorting the pre-registered depth "is not trivial". We had been undistorting with the calibrated K. On ground truth both give the same consistency, so session 1 runs VGGT both ways (`--no-undistort`) and the baseline decides. `evaluate.py` reads the mode from the inference `run.json`, so ground truth is always loaded the way the model saw the images.
- TUM depth is already corrected for the Kinect depth scale (checked on the TUM page), so no extra factor is needed.
- VGGT is pinned to commit `a288dd0f` for reproducibility. `run.json` records the installed commit.
- Confidence maps are saved as float32: VGGT's `1 + exp(x)` can exceed the float16 range. Depth and points stay float16.
- WP1 groups: 8 views, stride 10, a new group every 40 frames (half-overlapping), about 200 groups. Manifests and result tables go to the tracked `results/` folder; predictions stay on the GPU box and are regenerated when needed.
- The repo is public, so the box clones over HTTPS. No SSH agent forwarding to rented machines.

**Next**
- GPU session 1: run the guide and pick the intrinsics mode.
- Then WP2 manifests.

## 2026-12-08 – Project plan and WP1 foundations

**Done**
- Wrote the [project plan](project_plan.md): approach per work package, schedule up to the 24 Dec target and 26 Dec hard cutoff, and cut order if behind.
- Dependencies in `pyproject.toml`: a CPU-only core, plus an optional `[model]` extra (torch, VGGT) for the GPU machine.
- `va4mr.data.tum`: TUM loader. Matches RGB and depth by timestamp (≤ 20 ms), interpolates ground-truth poses at RGB timestamps (linear translation + slerp), and undistorts fr1/fr2.
- `va4mr.geometry`: SE(3)/Sim(3), Umeyama, (un)projection, and covisibility between two depth maps.
- `va4mr.metrics`: pairwise RRE/RTE + AUC@5/15/30, ATE after Sim(3), per-view and group-scale depth AbsRel/δ1, and per-pixel 3D error after one Sim(3).
- `va4mr.models`: `Prediction` format (one convention for every model, saved as compressed `.npz`), `OracleModel` (ground truth + controlled noise) and a `VGGTModel` adapter.
- Scripts: `download_tum.sh`, `make_manifest.py`, `run_inference.py`, `evaluate.py`.
- 20 unit tests on synthetic data. A further VGGT test is skipped until torch is installed.
- Added the VAMR mini-project requirements from the [RPG teaching page](https://rpg.ifi.uzh.ch/teaching.html) to the plan: 8-page self-contained report, all code and data must be reproducible, groups of 2–4. Also added a report outline, a reproducibility checklist and a suggested work split.

**Decisions**
- Evaluation and scores are numpy only, so they run on any laptop. Only inference needs the GPU box (vast.ai).
- `numpy<2` and `opencv-python`, because VGGT requires exactly these. Laptop and GPU box then resolve to the same versions.
- Undistort fr1/fr2. RGB and depth use the same undistortion map (depth with nearest neighbour) so they stay pixel-aligned. Undistorting changes the ground-truth covisibility by less than 0.03.
- Pose metrics are relative, so they don't depend on the arbitrary gauge or scale of the prediction. RTE does not fold the sign: a reversed direction counts as 180°. Pairs with a ground-truth baseline under 2 cm get no RTE.
- Covisibility treats pixels that land on a depth hole as *unknown*, not inconsistent. About 25–30% of Kinect pixels have no depth, and counting them made nearby views look like they barely overlap.
- Rotation and vector angles use `atan2` instead of `arccos`, which had about 2e-6° error at zero angle.
- `OracleModel` is a correctness check of the evaluation code: zero noise must give zero error, and injected noise the expected error. It is not a substitute for real runs: the GPU should not be the limiting factor, and real model runs happen on the rented GPU whenever needed.
- Deadlines: team target Thu 24 Dec, hard cutoff Sat 26 Dec. After that all time goes to the exam (7 Jan), so the official 4 Jan deadline is not used as buffer.
- Promoted the SIFT epipolar check (Sampson error under the predicted pose) to a must-have score. It is cheap, and it ties the project to the course's multiple-view geometry lectures (L06–L09).

**Issues / open questions**
- Ask the assistants whether our custom topic needs anything beyond the 8-page report and code, such as a proposal or a presentation.
- The VGGT adapter and `run_inference.py` have not run yet: there is no torch locally. The first GPU session must run `VA4MR_RUN_VGGT=1 pytest tests/test_vggt.py`. This compares our in-memory preprocessing with VGGT's `load_and_preprocess_images` and checks the output shapes.
- VGGT puts the principal point at exactly (W/2, H/2), and its K is kept as returned. Only the focal error is evaluated.

**Results**
- Oracle check on real fr1_xyz (9 groups × 8 views, stride 10): with zero noise the oracle gives 0 error on every metric (`outputs/eval/oracle_r0_t0_d0__clean_fr1_xyz/`). With 2° rotation, 2% translation and 5% depth noise it gives RRE 2.4° and a median 3D error of 5 cm (`outputs/eval/oracle_r2_t0.02_d0.05__clean_fr1_xyz/`). The manifest → `.npz` → evaluate chain also worked.
- Ground-truth consistency: among in-view pixels, 86–99% of re-projected ground-truth depths agree within 10%. So poses, depth, intrinsics and undistortion fit together.
- Even clean fr1_xyz groups (stride 10) span a wide range of overlap: the minimum pairwise overlap goes from 0.02 to 0.39. This is useful for the WP2 overlap bins.

**Next**
- `scripts/vast_setup.sh`, then GPU session 1: verify the VGGT preprocessing and get the clean baseline on dev + eval sequences.
- WP2 manifests: overlap bins, blur, distractors.

## 2026-12-08 – Project setup

**Done**
- Set up the repository structure: `src/va4mr/` package, `scripts/`, `configs/`, `notebooks/`, `tests/`, `docs/`.
- Added `pyproject.toml` so the package can be installed with `pip install -e ".[dev]"`.
- Added an import test (`tests/test_import.py`).

**Decisions**
- Used a `src/` layout, so code is tested against the installed package and not against whatever is in the working directory.
- Kept `data/` and `outputs/` out of git, along with model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`). Datasets and checkpoints are too large for git.

**Issues / open questions**
- If ROS Jazzy is sourced, its `PYTHONPATH` makes pytest load a ROS plugin, which fails with `No module named 'yaml'`.
  Workaround: run `env -u PYTHONPATH pytest`, or use a terminal where ROS isn't sourced.

**Next**
- Add dependencies to `pyproject.toml`.
- Add datasets to `data/` and write the first data-loading code.
