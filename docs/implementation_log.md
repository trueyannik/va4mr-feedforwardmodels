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

## 2026-12-27 – Additional experiments and report scripts

**Done**
- Five experiments that complement the main run, each with a script, committed results and the commands to repeat it: [additional_experiments.md](additional_experiments.md).
  - `run_group_size.py`: the 52 base groups with 4, 8, 16 and 32 images, both models (1,840 runs, float32 on an Apple M2 Pro).
  - `check_natural_blur.py`: main results without the groups with the most natural motion blur.
  - `evaluate_focal_spread.py`: a new score from the predicted focal lengths (`va4mr.scores.focal`).
  - `compare_epipolar_summaries.py`: share below 1 px against other limits, median, mean and root mean square.
  - `rerun_float32.py`: VGGT on all 131 fr1_desk groups in float32.
- `results/cameras/<model>.npz`: predicted poses and intrinsics of all 1,020 different groups (RTX 4090, `8ee3b3a`), about 0.6 MB per model. The errors of this run equal the committed tables up to rounding. Camera-only scores can now be computed without a GPU.
- `scripts/report/`: figures and tables of the report, from the committed results.
- 7 new tests in `tests/test_additional_experiments.py`.

**Decisions**
- **One image is left out in the focal length spread.** A distractor that does not disturb the reconstruction should only change its own focal length.
- **Figures align the predicted cameras by orientation, first camera and scale.** An alignment of the positions alone turns the viewing directions of a wrong path, although VGGT predicts them almost correctly. The metrics compare pairs and need no alignment.

**Results**
- More images do not prevent VGGT's failure with an unrelated image first: 47, 46, 44 and 44 of 52 groups fail.
- Focal length spread, held-out: AUROC 0.92 for VGGT, the same as the epipolar check. Better with blur (0.93 against 0.87), worse with distractors (0.86 against 0.96). For π³ 0.80, below the image-only baseline (0.91).
- The findings hold without the groups with the most natural blur.
- float32 and bf16 give the same label in all 131 fr1_desk groups.

## 2026-12-12 – GPU session 4: π³ on all scenarios

**Done**
- `bash scripts/run_pi3_sweep.sh` on an RTX 4090 at `fb1a1ff` (π³ `a65e87e`, torch 2.14.1).
  - All 68 tests passed, including the real π³ tests: preprocessing, fr1_xyz bounds, pinhole misfit, permutation equivariance and the distractor group.
  - Inference for all 1,124 groups took 40 min (VGGT: 31 min). The median forward pass of a 9-view group was 0.36 s (VGGT 0.42 s).
- `results/pi3/pi3_<scenario>/` copied back and checked: every group is present, with the same group IDs as VGGT, and no error value is missing. The box is destroyed; π³'s predictions were not kept. Rerunning inference on the same GPU type reproduces them.
- **Stage 6 (WP4) stopped on the box:** scikit-learn 1.10 changed `LogisticRegressionCV` (`C_` is now a number, `Cs` is deprecated).
  - `fit_lr` now works with both versions: identical output under 1.9.1 and 1.10.0, with no warnings.
  - Stage 6 then ran on the laptop from the CSVs (`results/pi3/stage6_laptop.log`).
- **Fold fix:** π³'s dev pool has only 5 failures, in 3 base groups.
  - With `GroupKFold`, 2 of its 5 folds had no failure. AUROC was then undefined, and scikit-learn silently fell back to the strongest regularisation.
  - The folds are now `StratifiedGroupKFold`, at most one per base group with a failure (max. 5).
  - VGGT's WP4 was rerun: only `lr_dev` changed (held-out 0.84 → 0.88, hidden 0.90 → 0.93). The WP4 entry is updated.
- `plot_detection.py`: the AUROC axis extends below 0.3 when needed, and π³'s selected scores have readable names. VGGT's figures are unchanged.

**Results**
- **π³ does not care where the distractor is:**

  | Distractor | VGGT first | VGGT middle | π³ first | π³ middle |
  |---|---|---|---|---|
  | Unrelated scene (52 groups) | 94% | 4% | 2% | 2% |
  | Hard: same room (22 groups) | 55% | 9% | 9% | 9% |

  - **Paired by base group:** no π³ group fails in one position only. VGGT has 47 (unrelated) and 10 (hard) groups that fail only when the distractor is first.
  - **Median AUC@30 with an unrelated distractor first:** π³ 0.92, VGGT 0.35.
- **π³ is not confidently wrong about the distractor:**
  - In both positions, the distractor is π³'s least confident view (median percentile 0).
  - It is π³'s most confident view in 0% (unrelated) and 9% (hard) of groups, the same first or middle. VGGT's point head does this in 98% / 77% of groups when the distractor is first.
  - **Per view:** π³'s confidence picks out the distractor in 86% of groups in either position (AUROC 0.94). VGGT's flips: 11% when first, 100% in the middle.
- **Other scenarios:**
  - **Clean groups:** the same accuracy (2.6% failures, median AUC@30 0.93 for both).
  - **Strong blur** (all views, 50 px): π³ fails 42% of groups, VGGT 92%.
  - **Isolated views:** π³ 21%, VGGT 38%.
- **Fewer failures, more of them hidden:**
  - π³ fails 66 of 753 held-out groups (VGGT: 126), 47 of them in the blur set.
  - 46 of the 66 are hidden (VGGT: 52 of 126).
- **For π³, the image-only baseline beats the model scores:**
  - **Own dev selection:** `combo_dev` 0.85 [0.81, 0.90] vs. image only (`in_matches_mean`) 0.91 [0.88, 0.93], a difference of −0.05 [−0.08, −0.02]. For hidden failures: 0.82 vs. 0.87.
  - **VGGT's selected scores:** `combo_dev` 0.79. Two-view reference 0.86, epipolar 0.85, confidence 0.63, image only 0.83.
  - **Confidence** says little about π³'s failures: `dconf_median` 0.63 pooled, and 0.16 on the 8 distractor failures.
  - **Depth vs. point map:** `dp_agree` is 1.0 for every π³ group (its world points are built from its local points), so this family carries no information. `dp_err_median`, the pinhole misfit, runs the wrong way (0.29).
  - **`lr_dev`:** 0.92 [0.90, 0.95], +0.02 [−0.01, 0.04] vs. image only. It is fit on 5 dev failures with C = 0.0008, i.e. close to a plain average of the standardised scores.

**Decisions**
- **Stage 6 ran on the laptop rather than being rerun on the box:** it needs only the CSVs.

**Issues / open questions**
- **The dev selection for π³ rests on 5 failures** (dev intervals about ±0.2). The held-out numbers with VGGT's selection are the second view, and they agree that the image-only baseline is hard to beat.
- **Whether the model scores help depends on the model.** For VGGT, they add most on distractors, i.e. the reference-frame failure. π³ doesn't make that failure, and its remaining failures (blur, fr1_room) show in the images.
- **The test values aren't in the log:** pytest captures the printed rotation differences and misfit, so the log shows only that the bounds held. `pytest -s` shows them.

**Next**
- Report figures:
  - failure rate by distractor position for VGGT vs. π³;
  - the failure gallery (VGGT predictions for fr1_desk are on the laptop).
- Report skeleton.

## 2026-12-12 – π³ setup checked before GPU session 4

**Done** (π³ cloned at `a65e87e`, CPU torch 2.15 in a throwaway environment; the laptop has no room for the weights)
- **Upstream code:**
  - the poses are camera-to-world with SO(3) rotations (SVD-orthogonalised);
  - `conf` holds logits;
  - the encoder is built without a download;
  - RoPE2D falls back to plain PyTorch, so nothing needs compiling.
- **Preprocessing:** identical to π³'s own loader (`test_preprocessing_matches_pi3` passes here now).
- **Weights:** the safetensors header of `yyfz233/Pi3` (fetched alone) matches the model at this commit: 1,210 tensors, 959M parameters, fp32, 3.8 GB, with nothing missing, extra or mis-shaped. `config.json`: large decoder, rope100, the defaults.
- **End to end with random weights** (5-view fr1_xyz group, distractor first):
  - forward, conversion, evaluation, all 29 group scores, and save/load (LANCZOS kept) all work;
  - reversing the view order changes the relative poses by < 0.0001°: the architecture is order-independent, and the permutation test's index math is right.
- **Fixes:**
  - `run.json` records only the commit of the model that ran (VGGT runs recorded π³'s as well);
  - the setup hint names the session-4 script;
  - the GPU guide mentions the expected RoPE2D warning.

**Issues / open questions**
- **Image scores at model resolution:** π³'s input-only baseline and epipolar scores are computed at 574×434, VGGT's at 518×392. The difference is small, and each model is compared with its own baseline. Noted in the plan.
- **CroCo licence header:** π³'s RoPE file comes from CroCo and carries CC BY-NC-SA 4.0. Academic use is fine; added to the plan's licence note.
- **Untested here:** accuracy with the real weights, and timing on the GPU. The box tests cover them (stage 1 of the sweep).

## 2026-12-11 – π³ adapter, ready for GPU session 4

**Done**
- New branch `feature/pi3-adapter` (from `feature/wp4-detection`).
- `va4mr.models.pi3_model.Pi3Model`. The details are in the plan's π³ section:
  - π³'s own preprocessing, replicated in memory;
  - intrinsics fitted from the local points (`va4mr.geometry.fit_intrinsics`);
  - depth from the local z; sigmoid confidence; the world frame kept as predicted.
- `ImageTransform` has a `resample` field (bicubic for VGGT, LANCZOS for π³). Old predictions still load (default bicubic). New `pi3_resize_transform`.
- Install: the setup script clones π³ at commit `a65e87e` into `third_party/Pi3` and adds it to the Python path. `run.json` records the commit.
- `run_inference.py --model pi3`. `evaluate_detection.py` gains `--model` (run-folder prefix) and `--selection-from` (reuse another run's dev selection).
- `scripts/compare_models.py`: two models on the same groups:
  - errors per scenario level;
  - paired first-vs-middle distractor counts;
  - how often the distractor is the most confident view (VGGT's depth and point heads separately);
  - held-out detection AUROC.
- `scripts/run_pi3_sweep.sh` for GPU session 4. The guide, plan and README are updated.
- Tests: all 59 that run here pass; the 5 π³ tests that need torch or the GPU run on the box. Here: the resize rule (640×480 → 574×434) and the intrinsics fit (exact on synthetic points, within 1% with noise and 10% low-confidence garbage). On the box: π³'s loader matches ours, fr1_xyz within loose bounds, the pinhole misfit of the local points, permutation equivariance (reversed order → same relative poses within 1°), and a 9-view distractor group.

**Decisions**
- **π³ code from a clone, not pip.** Its `pyproject.toml` lists only the top-level package, so a regular install from git can miss `pi3.models`.
- **No re-anchoring of π³'s world frame to the first view.** All metrics and scores are gauge-invariant (checked: pairwise relative poses, Sim(3)-aligned ATE and points, per-group depth scale), and keeping the frame avoids suggesting a reference view.
- **WP4 for π³ is run twice:** with its own dev selection (the same procedure as VGGT) and with VGGT's selected scores (whether the selection transfers across models).

**Results** (VGGT only, from `compare_models.py` on session-3 data, as the baseline for the question)
- Unrelated distractor, paired by base group: VGGT fails in 47 of 52 groups with the distractor first but not in the middle, and in 0 the other way round. Hard distractors: 10 vs. 0.
- The point head is more confident about the distractor than about every real view in 98% of unrelated-first groups and 77% of hard-first groups, and in none with the distractor in the middle. The depth head does not show this (25% / 36%).

**Issues / open questions**
- Nothing with π³ has run yet: no torch or GPU on the laptop. Everything that touches the model is covered by the box tests.
- Upstream now also offers "Pi3X". We use the original π³ (the ICLR paper).
- **Weight licence:** the GitHub README says CC BY-NC 4.0; the Hugging Face card says BSD-2-Clause for academic use, commercial use on request. Academic use is allowed under both, so the project is fine; there is no commercially licensed checkpoint (Pi3X is CC BY-NC 4.0 too). Details in the plan.
- π³'s depth-vs-point score is not comparable to VGGT's (see the plan). Compare that score family within a model only.

**Next**
- Commit and push `feature/pi3-adapter`; GPU session 4 (`bash scripts/run_pi3_sweep.sh`).

## 2026-12-11 – WP4: failure-detection evaluation (first pass)

**Done**
- `va4mr.detection`:
  - AUROC (rank-based, ties count half), AUPRC;
  - risk–coverage with ties broken at random in expectation, AURC and E-AURC;
  - Spearman ρ, rank-average combination, cluster bootstrap, top-1 accuracy.
- `scripts/evaluate_detection.py` → `results/wp4/` (3 min with 1,000 resamples):
  - `detection_groups.csv`: every split × pool × label × score;
  - `detection_views.csv`: per-view distractor detection;
  - `risk_coverage.csv`, and `detection.json` (definitions, dev selection, counts, code version).
- `scripts/plot_detection.py` → `risk_coverage.{pdf,png}`, `auroc_scenarios.{pdf,png}`.
- Tests: 57 pass (7 new; AUROC checked against scikit-learn, risk–coverage against hand-computed curves).

**Decisions**
- **Labels:** failure = AUC@30 < 0.7; hidden failure = failure with group AbsRel ≤ 6.5%. The hidden label compares hidden failures with successes and leaves the visible failures out.
- **Splits:** dev = fr1_xyz, fr1_desk; all reported numbers are on the four held-out sequences.
- **Pools:** each scenario with its clean controls. "All scenarios" drops the blur/distractor controls, which repeat the clean groups.
- **Intervals:** 95% cluster bootstrap over base groups, because a base group's blur levels and distractors are not independent. Differences to the baseline use paired resamples.
- **A score that cannot be computed counts as least reliable.**
- **Score selection on dev:** per family, the score with the best dev AUROC is the one reported on held-out:

  | Family | Selected score | Dev AUROC |
  |---|---|---|
  | confidence | `pconf_median` | 0.96 |
  | epipolar | `epi_inlier_1px` | 0.95 |
  | depth vs. point map | `dp_err_median` | 0.94 |
  | two-view reference | `ref5_trans_err` | 0.90 |
  | input-only | `in_matches_min` | 0.89 |
  | multi-view | `mv_overlap_mean` | 0.72 |

  Picking the best of ~30 scores on held-out would overstate the result.
- **Combinations:**
  - `combo_rank`: fixed before any WP4 number (`dconf_mean`, `dp_agree`, `mv_agree`, `epi_inlier`, `ref_rot_err`).
  - `combo_dev`: the rank average of the five dev-selected model scores.
  - `lr_dev`: logistic regression on all scores, fit on dev; calibration only.
- **Per view:** distractor detection only. Single views have no usable failure label (99th percentile of the per-view rotation error in the blur set: 5.7°).

**Results** (held-out sequences)
- **All scenarios** (753 groups, 126 failures, 52 of them hidden). "vs. image only" is the paired difference to `in_matches_min`:

  | Score | AUROC, failures | vs. image only | AUROC, hidden | vs. image only |
  |---|---|---|---|---|
  | `combo_dev` | **0.94** [0.92, 0.96] | +0.08 [0.04, 0.11] | **0.94** [0.90, 0.97] | +0.14 [0.08, 0.19] |
  | `epi_inlier_1px` | 0.92 [0.88, 0.94] | +0.05 [0.01, 0.09] | 0.91 | +0.11 [0.04, 0.17] |
  | `dp_err_median` | 0.91 [0.88, 0.93] | +0.04 [0.01, 0.08] | 0.91 | +0.11 [0.05, 0.17] |
  | `pconf_median` | 0.90 [0.86, 0.93] | +0.03 [−0.01, 0.07] | 0.90 | +0.10 [0.05, 0.16] |
  | `lr_dev` (calibration)¹ | 0.88 [0.84, 0.93] | +0.02 [−0.03, 0.07] | 0.93 | +0.13 [0.06, 0.20] |
  | `ref5_trans_err` | 0.87 | +0.00 | 0.82 | +0.02 |
  | `combo_rank` (pre-specified) | 0.86 | +0.00 | 0.87 | +0.07 |
  | `in_matches_min` (image only) | 0.86 [0.83, 0.90] | | 0.80 | |
  | `mv_overlap_mean` | 0.83 | −0.04 | 0.87 | +0.07 |

  ¹ Updated 12 Dec: the folds that choose its regularisation are now stratified by failure (see the GPU session 4 entry). Before: 0.84 / −0.03 / 0.90 / +0.10. No other number changed.

- **Risk–coverage:** the failure rate among the 80% of groups judged most reliable:

  | Ranking | All failures | Hidden failures |
  |---|---|---|
  | `combo_dev` | 5.1% | 1.3% |
  | image only | 8.1% | 5.0% |
  | random | 16.7% | 7.7% |

- **AUROC per scenario** (`combo_dev` / image only): distractor 0.97 / 0.68, blur 0.91 / 0.90, isolated 1.00 / 0.76, clean 0.91 / 0.83 (5 failures), overlap 0.89 / 0.84 (4 failures).
- **Distractor views** (114 held-out groups):
  - The view that nothing confirms (`mv_support`) is the distractor in 99.6% of groups (top-1; chance 11%), AUROC 0.998.
  - Two-view reference rotation: AUROC 0.99. Epipolar inliers: 0.97. Image-only match count: 0.98.
  - Confidence and depth-vs-point scores flip when the distractor is the first (reference) view: `pconf_mean` AUROC 0.07–0.22 for first vs. 0.93–1.00 for middle. VGGT is confident about its reference frame whatever it shows.

**Issues / open questions**
- **The gain needs the dev selection.** The pre-specified combination includes the weak `mv_agree` and `dp_agree` and is no better than the image-only baseline. The dev-selected scores do transfer: dev 0.90–0.96 → held-out 0.87–0.92.
- **Blur failures are predictable from the images alone:** no model score beats the match count there (`pconf_median` is worse: −0.07 [−0.13, −0.01]). The model scores add most where the images look fine: distractors and hidden failures.
- **The isolated-view AUROC of 1.0 separates fr1_room from the other sequences**: all held-out isolated failures are fr1_room. It says nothing about detection within a sequence.
- **Clean and overlap have 5 and 4 held-out failures:** intervals of ±0.1–0.2, no conclusions.
- **The learned combination transfers worse than the rank average** (0.88 vs. 0.94) and is not better than the image-only baseline (+0.02 [−0.03, 0.07]): 35 dev failures, a different scenario mix.

**Next**
- Report figures: failure gallery (confidence and error maps, `.ply` point clouds) for one hidden distractor failure and one blur failure.
- π³ adapter and GPU session 4; then rerun WP3 scores and WP4 on π³ with the same dev selection.
- Report skeleton.

## 2026-12-11 – GPU session 3: WP3 scores for all scenarios

**Done**
- Ran `scripts/run_wp3_scores.sh` at `c915a50` (no local edits) on a vast.ai RTX 4090: 58 min. 54 tests passed. Built the isolated manifest, then inference, evaluation and scores for all five scenarios → `results/wp3/vggt_{clean,overlap,isolated,blur,distractor}/` (1,124 groups). Scoring took under 3 min per scenario (468 blur groups in 2:49).
- Copied back and checked: every manifest group has its error and score rows (per group and per view), all runs record the same clean commit, the committed manifests are unchanged.
- Copied the fr1_desk predictions of all scenarios to `outputs/preds/vggt_s3_*` (131 groups, 2.4 GB, not committed) for developing scores on the laptop. Rescoring them needs the fr1_desk images, plus the three fr3 distractor scenes for the distractor groups.
- `compare_eval.py` labels runs with the same folder name by their parent folder too (`wp2/vggt_clean` vs `wp3/vggt_clean`). The GPU guide has the reprint commands for session 3; `vast_setup.sh` names the right run script.

**Decisions**
- `results/wp3/` is the input to WP4: errors and scores from the same predictions. `results/wp2/` stays as the WP2 record.

**Results**
- **Reproducibility:** errors are byte-identical to session 2 for all 1,100 shared groups: another box and another commit, same GPU model. Inference is deterministic on identical hardware and software.
- **Failures** (AUC@30 < 0.7) and hidden failures (also group AbsRel ≤ 6.5%, the session-2 proposal):

  | Scenario | Groups | Failures | Hidden |
  |---|---|---|---|
  | clean | 192 | 5 | 4 |
  | overlap | 240 | 6 | 3 |
  | isolated | 24 | 9 | 3 |
  | blur | 468 | 78 | 11 |
  | distractor | 200 | 67 | 50 |

- **Isolated set:** 24 groups. fr1_room 10, fr3_long_office_household 10, fr1_desk 2, fr1_desk2 2; fr1_xyz and fr2_desk have none. **All 9 failures are fr1_room** (9 of its 10 groups, strides 45–180, median RRE 7.4°). The fr3_long_office groups (strides 90–180) all succeed (median RRE 1.0°). So isolation alone does not break VGGT, and this failure class rests on one sequence.
- **Score medians per level** (confidence = `dconf_mean`, epipolar = `epi_inlier`, support = `mv_support_min`, reference = `ref_rot_err`):

  | Level | Fail | Confidence | Epipolar | Support | Reference |
  |---|---|---|---|---|---|
  | clean | 3% | 1.11 | 0.89 | 0.76 | 0.6° |
  | overlap < 0.2 | 3% | 1.06 | 0.68 | 0.52 | 2.6° |
  | isolated | 38% | 0.78 | 0.13 | 0.04 | 30° |
  | blur, all views 50 px | 92% | 0.28 | 0.64 | 0.67 | 4.5° |
  | distractor, unrelated | 49% | 0.19 | 0.54 | 0.00 | 2.0° |
  | distractor, hard | 32% | 0.61 | 0.64 | 0.00 | 1.9° |

  - Every score moves in the expected direction on the failing levels.
  - The support score is 0 for every distractor group and near 0 for the isolated set: it detects a view nothing confirms, whether or not VGGT then fails.
  - The 8-point reference has a lower floor than the 5-point one on clean VGGT predictions (median 0.6° vs. 1.1°). With ~20 matches per pair (isolated set) both references are noise (30° and 99°).
  - The input-only sharpness baseline drops with blur as much as the model scores do.

**Issues / open questions**
- Medians per level show that the scores react, not that they separate failed from successful groups within a level. That is WP4.
- The isolated failure class is one sequence. The report should present it as fr1_room at large strides, not as a general effect of isolation.

**Next**
- WP4 on the laptop from `results/wp3/`: AUROC / AUPRC per score for failures and for hidden failures, per scenario and pooled, against random and the input-only baselines; rank-average combination; per-view distractor detection; risk–coverage curves.
- π³ adapter; GPU session 4.

## 2026-12-11 – Two-view reference switched to the course's 8-point pipeline

**Done**
- Checked the project against the course page and the 2026 slides of L08–L10. Most components already map to lectures. The two-view reference used OpenCV's 5-point RANSAC, but the course teaches the 8-point algorithm in detail (L08, Exercise 06).
- `va4mr.scores.image_scores` now implements the course pipeline itself:
  - Hartley normalisation and the normalised 8-point algorithm with rank-2 enforcement (batched, so RANSAC evaluates 256 samples per step);
  - RANSAC with the L09 iteration count `k = log(1-p) / log(1-w^8)` (p = 0.99, at most 5,000 samples), inliers by the L08 epipolar-line distance (< 1 px);
  - `E = K_j^T F K_i`, the four (R, t) candidates from the SVD of E, linear triangulation and the cheirality check;
  - a nonlinear refinement of (R, t) on the inliers (robust least squares on the Sampson distance; L08 lists refinement after the normalised 8-point).
- `ref_rot_err`, `ref_trans_err`, `ref_rot_err_view_max` now come from this pipeline. The 5-point estimate stays as `ref5_rot_err`, `ref5_trans_err` (group and per view).
- Course mapping in the plan updated: L04 (blur kernel, Laplacian) and L07 (triangulation) added, lectures matched to exercises, L10 confirmed (ATE after a similarity alignment, Arun's 3D–3D alignment).
- Tests: 50 pass (4 new): F from exact matches (rank 2, matches the true F), RANSAC rejects 30% random outliers, both pipelines recover a known pose, and the 8-point pose stays within 0.5° under 0.3 px noise and 30% outliers.

**Decisions**
- **The course pipeline is the main reference, the 5-point one a comparison.** Both come from the same matches; WP4 shows which separates failures better, and the report uses that one.
- **Nonlinear refinement added.** Without it the 8-point pose is clearly worse than the 5-point one on real images (below).
- **Inliers in RANSAC by epipolar-line distance** (on the slides), the epipolar check itself stays on the Sampson distance (not on the slides; first-order reprojection error). The report says this in one sentence.

**Issues / open questions**
- Planar scenes are degenerate for the 8-point algorithm. The rendered-plane unit test therefore checks the 5-point columns. In TUM, near-planar pairs (a wall, the desk top) can give a wrong 8-point pose and so a high `ref_rot_err` for a correct prediction. This shows up as the heavier tail below.
- Scoring now takes about 2.5 s per group on one core (was 1.2 s), mostly the RANSAC and refinement for 28 pairs. On the GPU box this is still a few minutes for all scenarios.

**Results** (fr1_xyz, ground-truth poses via the oracle)
- Per pair (164 pairs): median rotation / translation-direction error and 90th-percentile rotation error.

  | Reference | Rotation median | Translation median | Rotation p90 |
  |---|---|---|---|
  | 8-point + RANSAC | 1.8° | 15° | 6.1° |
  | 8-point + RANSAC + refinement (used) | 1.2° | 6.7° | 7.3° |
  | 5-point RANSAC (OpenCV) | 1.4° | 7.3° | 3.5° |

  The calibrated 8-point variant (E directly from K-normalised points, also on the L08 slides) behaved like the uncalibrated one (1.8° / 15°).
- Per group (median over pairs; 18 clean groups): `ref_rot_err` 1.3° with ground-truth poses, 2.0° with 1° rotation noise, 3.4° with 2°; `ref5_rot_err` 1.7°, 2.1°, 3.1°.

**Next**
- Unchanged: commit, GPU session 3, WP4.

## 2026-12-11 – WP3 scores and the isolated-overlap set, ready for GPU session 3

**Done**
- New branch `feature/wp3-scores` (from `feature/wp2-scenarios` after the session-2 commit).
- `va4mr.scores`: all must-have scores, the classical two-view reference and the input-only baselines, per view and per group (definitions and columns in the [plan](project_plan.md#wp3-reliability-scores)):
  - `model_scores.py`: confidence statistics, depth vs. point map, multi-view depth consistency (reuses the covisibility code);
  - `image_scores.py`: SIFT matching at model resolution, Sampson-distance epipolar check under the predicted pose and intrinsics, 5-point RANSAC reference pose, sharpness and match counts;
  - `GROUP_DIRECTIONS` / `VIEW_DIRECTIONS`: whether higher or lower is more reliable, for WP4.
- `scripts/compute_scores.py`: scores for a manifest from cached predictions or the oracle, one process per core → `scores_groups.csv`, `scores_views.csv`, `scores.json`.
- `scenario_table.py` also prints score medians per scenario level when a run folder has scores.
- Isolated-overlap set: `make_scenarios.py isolated` (strides 20–180, keeps groups with `overlap_best_min` < 0.1, records `n_isolated`). The candidate search is now shared with the overlap bins; the refactored code reproduces the committed fr1_xyz overlap groups exactly.
- `scripts/run_wp3_scores.sh` for GPU session 3: inference on all manifests (clean, overlap, isolated, blur, distractor), then errors and scores from the same predictions into `results/wp3/vggt_<scenario>/`. The GPU guide, README and plan are updated; π³ moves to session 4.
- Tests: 46 pass (9 new). The key one renders a textured plane from four cameras, so SIFT finds real matches: with the true poses over 90% of matches are epipolar inliers, with 3° rotation noise under 30%. Others: Sampson distance on synthetic 3D points, 5-point pose recovery, depth/point and multi-view scores flag a corrupted view, an unrelated view gets no matches, and every score column has a direction.

**Decisions**
- **Errors and scores from the same predictions:** session 3 re-runs inference for every scenario instead of reusing session 2's errors, because predictions differ slightly between boxes (≤ 0.03° RRE).
- **Epipolar threshold 3 px** at model resolution (518 px wide). With ground-truth poses on fr1_xyz the median Sampson distance is 0.9 px; 84% of matches are below 3 px, the rest are wrong matches. The ratio saturates beyond ~2° of error, so `epi_inlier_1px`, `epi_inlier_10px` and the threshold-free `epi_sampson` are kept for the threshold ablation.
- **Scores keep their natural units** (a confidence, a fraction, an angle) instead of being negated; WP4 orients them with the direction tables.
- The two-view reference runs on the same matches as the epipolar check, so it costs only the RANSAC.

**Issues / open questions**
- **The scores are only checked with the oracle.** How well they separate VGGT's real failures is the open question for session 3 and WP4.
- Epipolar blind spot: errors that move points along their epipolar lines (e.g. rotation about the vertical axis with a sideways baseline) are invisible to it. The multi-view score covers them.
- The two-view reference has a noise floor (~1° rotation, ~7° translation direction on fr1_xyz with ground-truth poses), and it degrades with blur even when the predicted pose is right (fewer matches). It partly measures image quality.
- Multi-view agreement with the oracle is only ~0.7, because the oracle fills Kinect holes with the median depth. Real predictions are dense, so this says nothing about VGGT.
- fr1_xyz has no isolated groups. If the other sequences have few, the hard-distractor groups are the fallback: they contain an unseen frame of the same room with a known pose, so they can be re-evaluated with that view counted.
- Parallel scoring on this laptop gets about 3 s per group per process (memory bandwidth, 8 physical cores). On the box, 1,100 groups should still take only minutes.

**Results** (laptop, fr1_xyz, oracle)
- Group-level epipolar inlier ratio: ground-truth poses 0.84 at 3 px; 2° rotation noise 0.21.
- Blur manifest with the oracle (poses independent of blur): sharpness drops from 2.0 to 0.5 and the weakest view's match count from 200 to 13 at 50 px on all views, while the epipolar ratio stays at 0.36–0.48. Blur alone therefore doesn't make the epipolar check fire; only wrong poses do.

**Next**
- Commit and push `feature/wp3-scores`; GPU session 3 (`bash scripts/run_wp3_scores.sh`).
- WP4 on the laptop with the session-3 CSVs: AUROC, AUPRC, Spearman and risk–coverage per score and scenario, rank-average combination, per-view distractor detection.

## 2026-12-11 – GPU session 2: WP2 sweep

**Done**
- Ran `scripts/run_wp2_sweep.sh` on a vast.ai RTX 4090 (80 GB disk) at commit `367476e`. Every `run.json` and `eval.json` records that commit with no uncommitted code changes.
- Tests: 41 passed, none skipped, including the 4 real-VGGT tests and the new 9-view perturbed-group test.
- Manifests built on the box: `results/manifests/wp2_{overlap,blur,distractor}.jsonl` (240 / 468 / 200 groups) with `.meta.json`.
- VGGT inference and evaluation, raw intrinsics, 1,100 groups in total: clean (WP1 manifest again) 192, overlap 240, blur 468, distractor 200. All groups have predictions and results, none missing. Results are in `results/wp2/vggt_{clean,overlap,blur,distractor}/` plus `session.log`.
- Runtime: 50 min in total. 0.36 s per 8-view forward pass (0.41 s with 9 views); inference 30 min, evaluation 15 min.
- `results/` copied back with `rsync`. Predictions were not copied back.

**Checks**
- **The clean re-run reproduces WP1.** Per group, RRE differs by at most 0.03° (GPU nondeterminism), and group AbsRel, 3D error and focal error by at most 0.3%. RTE changed as intended with the 5 cm baseline (median 2.68° → 2.47°); through RTE this also moves AUC@30 in a few groups (by up to 0.18).
- **The clean controls are identical to the clean run:** zero difference in all 52 blur and 52 distractor controls.
- Every hard distractor has ground-truth overlap below 0.05 (highest 0.045).

**Results: clean** (192 groups, new metrics) — RRE 0.48°, RTE 2.47°, AUC@30 0.935, ATE 5.4 mm, AbsRel (group) 4.0%, `pt_err_rel` 4.2%, focal error 2.3% (medians). 5 groups have AUC@30 < 0.7.

**Results: overlap** (240 groups, 10 per bin and sequence; all bins filled on all 6 sequences)

| Overlap bin (worst pair) | RRE ° | RTE ° | AUC@30 | AbsRel (group) | Scale spread | AUC@30 < 0.7 |
|---|---|---|---|---|---|---|
| ≥ 0.7 | 0.37 | 3.67 | 0.96 | 3.7% | 0.003 | 0% |
| 0.4–0.7 | 0.55 | 3.32 | 0.92 | 4.3% | 0.007 | 5% |
| 0.2–0.4 | 0.74 | 2.96 | 0.92 | 4.1% | 0.009 | 2% |
| < 0.2 | 1.06 | 2.68 | 0.92 | 4.7% | 0.018 | 3% |

- Rotation error and cross-view scale inconsistency grow steadily as overlap falls (Spearman ρ with `overlap_min`: `rre_mean` −0.70, `scale_spread` −0.70), but **VGGT almost never fails** here: 6 of 240 groups have AUC@30 < 0.7.
- RTE even improves with less overlap (ρ = +0.19): low-overlap groups have longer baselines, so the translation direction is better defined.
- **The lowest bin does not isolate any view.** Its median `overlap_best_min` (worst view's best partner) is 0.52; only 2 of 240 groups have a view whose best partner overlaps < 0.1. With 8 views at strides ≤ 45, every view still has a neighbour that sees the same scene. fr1_room is the only sequence with failures in the lowest bin (2 of 10).

**Results: blur** (52 base groups; median change against each group's own clean control)

| Blur | ΔAUC@30 | ΔRRE ° | ΔRTE ° | ΔAbsRel (group) | ΔFocal err | AUC@30 drops > 0.1 | AUC@30 < 0.7 |
|---|---|---|---|---|---|---|---|
| one view, 15 px | −0.00 | +0.00 | +0.1 | +0.0 pt | +0.0 pt | 0% | 4% |
| one view, 30 px | −0.02 | +0.06 | +0.7 | +0.1 pt | +0.1 pt | 12% | 4% |
| one view, 50 px | −0.08 | +0.23 | +2.5 | +0.4 pt | +0.3 pt | 38% | 12% |
| all views, 15 px | −0.02 | +0.03 | +0.5 | +0.4 pt | +0.8 pt | 8% | 6% |
| all views, 30 px | −0.14 | +0.60 | +4.6 | +1.9 pt | +12 pt | 67% | 25% |
| all views, 50 px | −0.38 | +2.30 | +14.1 | +5.7 pt | +43 pt | 100% | 92% |

- One blurred view barely matters; VGGT leans on the sharp views. Blurring every view breaks it from 30 px on.
- **The focal length collapses under blur:** median focal error 2% → 14% (30 px) → 46% (50 px). Depth degrades less: group AbsRel 4.3% → 10%.
- The 5 px level changes nothing and could be dropped from figures.

**Results: distractor** (median change against each group's own clean control; hard distractors for 22 bases)

| Distractor | Groups | ΔAUC@30 | ΔRRE ° | ΔRTE ° | ΔAbsRel (group) | Δ`pt_err_rel` | AUC@30 < 0.7 |
|---|---|---|---|---|---|---|---|
| unrelated, first | 52 | −0.55 | +1.67 | +24.0 | +0.8 pt | +4.0 pt | 94% |
| unrelated, middle | 52 | −0.00 | +0.00 | +0.1 | +0.0 pt | +0.2 pt | 4% |
| hard, first | 22 | −0.19 | +0.71 | +6.4 | +0.3 pt | +0.6 pt | 55% |
| hard, middle | 22 | −0.00 | −0.00 | +0.1 | +0.0 pt | +0.1 pt | 9% |

- **Position is everything.** In the middle, a distractor changes nothing, even an unrelated scene. As view 0 (VGGT's reference), it breaks the poses of the 8 true views: median AUC@30 falls to 0.35 with an unrelated image and to 0.67 with a hard one (all clean controls: 0.91).
- **These failures are hidden in the depth:** group AbsRel rises by under 1 point and scale spread stays small, while the poses are badly wrong. Of the 67 distractor groups with AUC@30 < 0.7, 50 (75%) keep their group AbsRel within the clean 90th percentile (6.5%). For blur that share is 14% (11 of 78), because blur also degrades the depth.
- All three unrelated fr3 scenes have the same effect (AUC@30 0.33–0.40).
- Hard distractors exist for 22 of 52 bases: fr1_room 10, fr3_long_office_household 8, fr1_desk 2, fr1_desk2 2. fr1_xyz and fr2_desk have none (the camera never stops seeing the desk), so the hard results come mostly from fr1_room and fr3.

**Decisions**
- **Failure classes for WP3/WP4:** distractor at position 0 (unrelated and hard) and all-view blur ≥ 30 px. The overlap scenario gives a graded difficulty (rotation error, scale spread) for Spearman analyses, but too few failures for AUROC on its own.
- **Proposal for "hidden failure"** (to agree on in the team): AUC@30 < 0.7 while group AbsRel stays within the clean 90th percentile (6.5%), i.e. the depth looks normal but the cameras are wrong. The distractor-first groups are the main source.

**Issues / open questions**
- **The overlap scenario lacks truly isolated views.** Option: add a small "isolated" set chosen by `overlap_best_min` < 0.1 (larger strides or non-uniform frame choice), ~50 groups and a few GPU minutes in the next session. Overlap is on the never-cut list, so this is worth doing before the 21 Dec freeze.
- **Predictions were not copied back.** WP3 needs them. Re-running one scenario takes 5–13 min of inference, so the scores can be computed in the next GPU session, or a dev subset can be regenerated and copied back.
- The hard-distractor set is small (22 bases, 44 groups) and skewed towards fr1_room and fr3. Report it per sequence, or relax the threshold (e.g. 0.1) in a later session to cover more bases.

**Next**
- Commit `results/manifests/wp2_*` and `results/wp2/`; merge WP1, then WP2 into `main`.
- WP3 must-have scores, developed against these failure classes (distractor-first, blur-all ≥ 30 px) and the clean negatives. Per-view distractor labels are in `views.csv`.
- Decide on the isolated-overlap supplement and the hidden-failure definition.

## 2026-12-11 – WP2 scenarios ready for GPU session 2

**Done**
- New branch `feature/wp2-scenarios`, based on `feature/wp1-baseline` (`main` does not have WP1 yet).
- `va4mr.data.perturb`: motion blur (linear kernel, bilinear splat, any length and angle) and distractor insertion. `load_group` applies the perturbations from `GroupSpec.perturbation` (one dict or a list) in order.
- `GroupData.view_info`: per view the sequence, timestamp and perturbation labels (`is_distractor`, `blur_px`, ...). `views.csv` now carries them, so WP3/WP4 get per-view labels for free.
- `va4mr.data.scenarios` and `scripts/make_scenarios.py` (`overlap`, `blur`, `distractor` subcommands; one process per sequence). Design in the [plan](project_plan.md#wp2-controlled-failure-scenarios).
- Overlap code: `overlap_matrix` / `overlap_stats` (new `overlap_best_min`), and `SequenceOverlap`, which memoises depth maps and pairs to search many candidate groups quickly (fr1_xyz: 419 candidates in 21 s).
- Metric changes from the WP1 analysis:
  - RTE baseline threshold 2 → 5 cm (default in `evaluate_group`, `pose_metrics`, and `evaluate.py --min-baseline`). On the fr1_xyz test group, 25 of 28 pairs still get an RTE.
  - `pt_err_rel`: median 3D error / median ground-truth depth, per group and per view.
- `run.json` and the new `eval.json` record our repo commit and a dirty flag (uncommitted changes under `src/`, `scripts/`, `pyproject.toml`; results files don't count).
- `OracleModel` handles distractors: the gauge follows the first evaluated view, and views without a ground-truth pose get the identity.
- `scripts/scenario_table.py`: errors per scenario level (overlap bin, blur mode × length, distractor kind × position).
- `scripts/run_wp2_sweep.sh` for GPU session 2: tests → data → WP2 manifests → inference + evaluation of clean (WP1 manifest, new metrics), overlap, blur and distractor → tables. The [GPU guide](gpu_session.md) now covers both sessions; `vast_setup.sh` also downloads the distractor pool.
- Tests: 37 pass locally (16 new: blur kernel and image, blur and distractor loading, oracle with a distractor at positions 0 and 2, manifest round-trip, overlap stats, overlap sampling, base selection, blur and distractor variants). New real-VGGT smoke test on a blurred 9-view group with a distractor (runs on the GPU box; its body passes locally with the oracle in place of VGGT).

**Decisions**
- **Distractors are inserted, not swapped in:** the 8 true views are exactly the clean control's, so any change in error is due to the distractor. The model sees 9 views.
- **Hard distractor = same sequence, no ground-truth overlap** (< 0.05 with every group view, both directions, ≥ 3 s away). Same room, lighting and camera, but nothing to match geometrically. A distractor from another sequence has no ground-truth pose (NaN), because each sequence has its own world frame.
- **Unrelated pool:** three small fr3 scenes that look nothing like the offices (1.2 GB): `fr3_cabinet`, `fr3_structure_texture_far`, `fr3_nostructure_texture_far`.
- **Single-view blur never hits the reference view 0**, so blur and reference effects are not mixed. The reference effect is measured with distractor position 0 vs. the middle.
- **Severity is the only variable within a base group:** the same blurred view and angles for every length, the same distractor frame at both positions. All random choices are stored in the manifest, seeded per base group (not per run), so adding sequences does not change existing groups.
- **Bases:** from the WP1 manifest with no shared frames (52 groups). Fewer than 10 for fr1_xyz/desk/desk2, which are short; independence matters more than count here.
- **Manifests are built on the GPU box**, which has all sequences. Locally there is only fr1_xyz (7.6 GB disk free), which was used to check everything.
- Blur in sRGB space, like ImageNet-C, rather than in linear light.

**Issues / open questions**
- WP3 needs predictions, which stay on the box (~26 MB per group, ~30 GB for session 2). Options: copy back one dev sequence (the guide has an rsync filter for `fr1_desk_*`), compute the scores on the box, or re-run inference when needed (minutes). To decide before WP3 starts on 16 Dec.
- Hard-distractor availability on the other sequences is unknown until the box builds the manifest. The guide says how to relax the threshold if most bases get none.
- The lowest overlap bin (< 0.2) on fr1_xyz still has `overlap_best_min` ≈ 0.65: every view has a good partner. Sequences with more motion (fr1_room, fr2_desk) should reach real isolation; check the bins after session 2.
- Still open: a written definition of "hidden failure", and whether π³ may be cut.

**Results** (laptop, fr1_xyz only, oracle)
- Overlap manifest for fr1_xyz: 40 groups, 10 per bin. Median `overlap_min` per bin: 0.07 / 0.31 / 0.57 / 0.88.
- Oracle without noise on overlap, blur and distractor manifests (148 groups): every error ≤ 3e-8, including with a distractor at position 0. With 2° rotation and 5% depth noise: RRE 2.5°, AbsRel 4.0%, as in WP1.
- Blur of 5/15/30/50 px checked visually on one fr1_xyz view: 5 px is barely visible, 50 px removes most texture.

**Next**
- Merge WP1 into `main` (review), then this branch.
- GPU session 2: `bash scripts/run_wp2_sweep.sh` ([guide](gpu_session.md)). Commit `results/manifests/wp2_*` and `results/wp2/`.
- WP3 must-have scores on the session-2 predictions.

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
