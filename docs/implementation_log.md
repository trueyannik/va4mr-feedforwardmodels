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

## 2026-12-08 – GPU session 1: WP1 baseline

**Done**
- Ran [the GPU session guide](gpu_session.md) on a vast.ai RTX 4090 (24 GB, PyTorch 2.14.1 + CUDA 13.0, Python 3.12), at commit `c4be8cb` with VGGT `a288dd0f`.
  - Instance: vast.ai PyTorch template, SSH launch mode, 64 GB disk. The repo was cloned over HTTPS, then `vast_setup.sh` and `run_wp1_baseline.sh` ran unchanged.
  - Setup downloaded all 6 sequences and left 58 GB free.
  - `results/` was copied back to the laptop with `rsync` (the command is in the guide).
- Tests: 24 passed, including all three real-VGGT tests (preprocessing identical to VGGT's loader, forward shapes, fr1_xyz sanity bounds).
- 192 clean groups (8 views, stride 10, a new group every 40 frames) over 6 sequences: fr1_desk 13, fr1_desk2 14, fr1_room 33, fr1_xyz 18, fr2_desk 53, fr3_long_office_household 61.
- VGGT inference and evaluation in both intrinsics modes, 192 of 192 groups each. Results are in `results/wp1_baseline/` (`groups.csv`, `views.csv`, `summary.csv`, `run.json` per mode, plus `session.log`). The manifest is in `results/manifests/wp1_clean.jsonl`.
- Runtime: 16 s to load the model, 0.37 s per 8-view forward pass, about 4.8 min of inference per mode, about 17 min for the whole script including tests and data checks.
- Analysis on the laptop: mode comparison with `compare_eval.py`, error distributions and tails, correlation of errors with ground-truth overlap, and the short-baseline RTE check on fr1_xyz.
- Code changes after the analysis:
  - raw mode is now the default: `TumSequence(undistort=False)`;
  - `run_inference.py` and `evaluate.py`: `--no-undistort` replaced by `--undistort`; `evaluate.py` falls back to raw when `run.json` has no mode;
  - `run_wp1_baseline.sh` passes `--undistort` for the undistorted run, so it still reproduces both modes;
  - `tests/test_tum.py`: raw is tested as the default, undistortion with an explicit `undistort=True`;
  - the GPU guide, plan and README were updated to match.
- WP1 status set to Done.

**Decisions**
- **Intrinsics: raw images with the ROS default K** (TUM's recommendation) are now the default; `--undistort` keeps the other mode available.
  - In fr1/fr2 groups, raw had lower depth error in 125 of 131 groups, lower 3D error in 124, lower focal error in 99, and lower pose error in about 82.
  - The medians over all groups (undistorted → raw): AbsRel 4.5% → 3.9%, 3D error 9.4 → 5.4 cm, focal error 3.2% → 2.3%.
  - fr3 was identical in both modes, as expected (control).
- WP4 failure labels must not use the maximum pairwise RTE, because of the short-baseline noise described below. Use AUC@30 or mean/median RTE, or skip pairs closer than about 5 cm. The plan now says this.
- The 3D point error should be reported relative to the median scene depth.
- Clean TUM gives very few failures (see the tails below). The failure classes for WP3/WP4 therefore come from the WP2 scenarios, as the plan assumed; clean groups serve as the negative class and set the thresholds.

**Issues / open questions**
- RTE on short baselines: on fr1_xyz, a view's worst RTE grows as its shortest baseline shrinks (ρ = −0.64 over 144 views); rotation error does not (ρ = +0.18). Groups with `rte_max` ≈ 35° all contain pairs only 2.7–3.4 cm apart. Raising the RTE threshold from 2 to 5 cm, or weighting by baseline, needs predictions again. Recomputing in the next GPU session takes about 5 minutes.
- The 3D error in metres doesn't follow overlap (ρ ≈ −0.05), because it depends on scene depth (fr3: 10 cm median with good poses and 4% depth error).
- The manifest's overlap values were computed in undistorted mode. On ground truth both modes differ by less than 0.03, so they are kept.
- Predictions (`outputs/preds/`, about 10 GB) were not copied back. They are lost once the instance is destroyed. The two metric fixes above therefore need a re-run (about 5 min per mode).
- `run.json` records the VGGT commit but not our own repo commit or whether the tree had uncommitted changes. Worth adding before the WP2 sweep.
- Still open from the plan review: a written definition of "hidden failure" (proposal: high error while the model's confidence stays within its clean-data range), and whether π³ may be cut if time runs out.
- Session hiccups, no effect on the results:
  - The first rented instance had only a 16 GB disk; it was destroyed and a 64 GB one rented. The guide already asks for ≥ 60 GB.
  - `rsync -e ssh -p <PORT>` fails; the ssh command needs quotes: `-e "ssh -p <PORT>"`.
  - Two warnings during the run are harmless: VGGT's `torch.cuda.amp.autocast` deprecation, and the Hugging Face hub asking for a token (downloads work without one).

**Results: intrinsics modes** (medians over all 192 groups)

| Mode | RRE ° | RTE ° | AUC@30 | ATE mm | AbsRel (view) | AbsRel (group) | 3D err cm | Focal err |
|---|---|---|---|---|---|---|---|---|
| undistorted | 0.50 | 2.82 | 0.924 | 5.5 | 4.5% | 4.7% | 9.4 | 3.2% |
| raw (chosen) | 0.48 | 2.68 | 0.929 | 5.4 | 3.9% | 4.0% | 5.4 | 2.3% |

**Results: raw mode per sequence** (medians over groups)

| Sequence | Groups | RRE ° | RTE ° | AUC@30 | ATE mm | AbsRel (group) | Focal err |
|---|---|---|---|---|---|---|---|
| fr1_desk | 13 | 1.02 | 2.73 | 0.92 | 11.5 | 3.4% | 2.0% |
| fr1_desk2 | 14 | 1.33 | 3.42 | 0.90 | 16.4 | 5.0% | 1.7% |
| fr1_room | 33 | 1.05 | 5.90 | 0.82 | 15.0 | 4.7% | 1.7% |
| fr1_xyz | 18 | 0.73 | 4.52 | 0.87 | 9.3 | 5.2% | 1.2% |
| fr2_desk | 53 | 0.36 | 2.42 | 0.94 | 3.9 | 3.0% | 2.6% |
| fr3_long_office_household | 61 | 0.37 | 1.83 | 0.95 | 4.2 | 4.0% | 3.1% |
| **all** | 192 | 0.48 | 2.68 | 0.93 | 5.4 | 4.0% | 2.3% |

- The handheld fr1 sequences (fast motion) are clearly harder than fr2/fr3. fr1_room is the hardest, with AUC@30 0.82.
- Tails over all groups: `rre_max` 99th percentile 4.0° (max 4.5°); AUC@30 < 0.7 in only 7 groups (fr1_room 5, fr1_desk2 2); group AbsRel > 10% in 3 groups.
- **Overlap predicts error even on clean data.** Spearman ρ with the worst pairwise ground-truth overlap: `rre_mean` −0.80, `scale_spread` −0.76, `abs_rel_group` −0.51, AUC@30 +0.48. The worst pair overlap predicts better than the worst overlap with the reference view (`rre_mean`: −0.80 vs −0.66).
- Clean groups already span overlap 0.0–0.93 (worst pair, median 0.38). Per WP2 overlap bin: < 0.2: 59 groups, 0.2–0.4: 42, 0.4–0.7: 74, ≥ 0.7: 17. So the low bins can be filled from natural variation, but the high-overlap bin needs a smaller stride.

**Next**
- WP2: perturbation support in `load_group` (blur, distractor) and the overlap-binned manifests, including extra high-overlap groups with a smaller stride.
- Relative 3D error and a stricter RTE baseline threshold, evaluated at the next GPU session.
- Record our repo commit and a dirty flag in `run.json`.
- GPU session 2: full VGGT sweep over the WP2 manifests, plus the WP1 re-run for the metric fixes.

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
