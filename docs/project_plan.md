# Project plan

Roadmap for the work packages in the [README](../README.md#work-packages). Record progress and deviations in the [implementation log](implementation_log.md).

**Goal:** show *when* VGGT (and later π³) produce plausible-but-wrong reconstructions on TUM RGB-D, and *whether training-free scores detect it*.

**Constraints**
- **Deadlines:**
  - Team target: **Thu 24 Dec 2026**, with report and repo complete.
  - **Hard cutoff: Sat 26 Dec 2026.** The project is submitted by then, and there is no project work after it. From 27 Dec all time goes to preparing for the written exam on Thu 7 Jan 2027.
  - The official course deadline (Mon 4 Jan 2027, see [course requirements](#course-requirements-vamr-mini-project)) is **not** used as buffer.
- No local CUDA GPU. Inference runs on a rented GPU (vast.ai).
- Order: VGGT first, π³ later, behind the same model wrapper.

## Course requirements (VAMR mini-project)

From the [RPG teaching page](https://rpg.ifi.uzh.ch/teaching.html), *Vision Algorithms for Mobile Robotics*, Fall 2026, as of 8 Dec 2026:

| Item | Requirement | What it means for us |
|---|---|---|
| Status | Optional; up to **+0.5** on the written exam grade. Best Mini-Project Award for the most outstanding submission. | |
| Team | Groups of **2–4 people**. | Split the work packages between people (see [work split](#work-split)). |
| Deadline | **Mon 4 Jan 2027, 23:59:59**, submitted by e-mail to the exercise assistants. | We submit by our own hard cutoff, Sat 26 Dec. |
| Report | **8 pages**, self-contained: approach, main results and supporting evidence. It must be assessable from these pages alone. | Plan figures and tables for 8 pages from the start (see [report outline](#report-outline)). |
| Supplementary | Optional: further experimental details, extra results. | Per-sequence tables, failure gallery, ablations. |
| Reproducibility | **All code and data needed to reproduce the reported results**, with clear instructions. | See [reproducibility](#reproducibility). Manifests and result tables must be committed, not only kept in `outputs/`. |

There is no fixed project statement this year: the VO project table on the page is commented out, so a custom topic like ours is the case to plan for.

### Link to the course material

Where possible, the method builds on algorithms from the lectures. This makes the report fit the course and gives classical, training-free reference checks for a learned model. Checked against the 2026 slides of L08–L10 on 11 Dec:

| Our component | Lecture (exercise) |
|---|---|
| Camera model, intrinsics, (un)distortion, (un)projection | L02 Image formation, L03 Camera calibration |
| Motion-blur scenario (convolution with a line kernel); sharpness baseline (variance of the Laplacian) | L04 Filtering & edge detection |
| SIFT detection, description and matching (ratio test) for the epipolar check and the input-only baseline | L05–L06 Point feature detectors (Ex. 04) |
| Linear triangulation; cheirality check | L07 Multiple-view geometry 1 (Ex. 05) |
| Epipolar constraint, essential and fundamental matrix, `E = K_j^T F K_i`, decomposition of E | L08 Multiple-view geometry 2 (Ex. 06) |
| Normalised 8-point algorithm (Hartley), rank-2 enforcement, epipolar-line distance, nonlinear refinement | L08 (Ex. 06) |
| RANSAC with the adaptive iteration count `k = log(1-p) / log(1-w^8)`; 8-point vs. 5-point RANSAC | L09 Multiple-view geometry 3 (Ex. 07) |
| Trajectory evaluation (ATE after a similarity alignment); 3D–3D alignment (Arun '87; Umeyama adds the scale); reprojection error | L10 Multiple-view geometry 4 |
| VGGT / π³ as learned multi-view geometry | L12b Deep learning |

Because of this, the **epipolar check is promoted from "Should" to "Must"** in WP3, and the **two-view reference is the course pipeline** (normalised 8-point + RANSAC + decomposition + cheirality, implemented in `va4mr.scores.image_scores`), with OpenCV's 5-point RANSAC as a comparison.

Not on the slides: the **Sampson distance** used by the epipolar check. L08 lists four error measures (algebraic, directional, epipolar-line distance, reprojection error); Sampson is the standard first-order approximation of the reprojection error and is close to the epipolar-line distance. The report should say so in one sentence. Unused lectures: L11 (KLT), L12a (place recognition: related to distractor detection; our match-count baseline is the simplest version), L13 (VIO), L14 (event cameras).

## Design principles

1. **Evaluation and scoring are plain numpy/OpenCV and run on CPU.** Only the model adapters need torch/CUDA. They live behind the optional `[model]` extra, so laptops never install CUDA wheels.
2. **`OracleModel`** turns ground truth plus controlled noise into predictions in the same format as a real model. It checks the evaluation code against known answers: perfect predictions must give zero error, and injected noise must come out as the expected error. It is a correctness check, not a workaround for missing GPU time. The GPU is not meant to be the limiting factor, and real model runs happen on the rented GPU whenever they are needed.
3. **GPU work is a batch job.** `manifest → inference → evaluate → score` runs in one command on the rented box. Only small result tables and half-resolution predictions are copied back. VGGT takes about 0.1–0.3 s per 8-frame group on a 24 GB card, so a full scenario sweep (1–2k groups) is roughly 1–2 GPU-hours. Setup and data download take longer than inference.

## WP1: Baseline (VGGT on clean TUM groups)

**Data** (`va4mr.data.tum`)
- Parse `rgb.txt`, `depth.txt` and `groundtruth.txt`, and match frames by timestamp (max difference 20 ms, like TUM `associate.py`).
- Interpolate ground-truth poses at RGB timestamps: linear for translation, slerp for rotation. TUM poses are camera-to-world.
- Depth PNG ÷ 5000 gives metres; 0 means invalid.
- Intrinsics: raw fr1/fr2 images with TUM's recommended ROS default K (fx = fy = 525). GPU session 1 compared this against undistorting with the official calibration, and raw gave lower depth and 3D errors in almost every group. fr3 images are already undistorted and use their calibration.

**Sequences** (all with public ground truth)

| Role | Sequences |
|---|---|
| Dev (design scores, choose thresholds) | `fr1_xyz`, `fr1_desk` |
| Held-out evaluation (final numbers) | `fr1_desk2`, `fr1_room`, `fr2_desk`, `fr3_long_office_household` |
| Distractor pool | other fr3 scenes |

**Model wrapper** (`va4mr.models`)
- The `Prediction` dataclass uses one convention for every model, at model resolution: `w2c` (S×4×4, OpenCV), `K` (S×3×3), `depth`, `depth_conf`, `points_world` (S×H×W×3) and `points_conf`. It also stores the resize/crop metadata needed to bring ground truth to model resolution.
- `VGGTModel`:
  - Loads `VGGT.from_pretrained("facebook/VGGT-1B")`, runs in bf16 autocast, and decodes cameras with `pose_encoding_to_extri_intri`.
  - Preprocesses images in memory (so perturbed images work), matching VGGT's `load_and_preprocess_images` "crop" mode: 640×480 → 518×392.
  - VGGT treats frame 0 as the reference frame. This matters for distractor placement.

**Pose metrics** (`va4mr.metrics.pose`)
- Pairwise relative rotation error and translation-direction error (RRE/RTE in degrees), and AUC@{5,15,30}. These are scale-invariant and the same as in the VGGT paper.
- RTE is skipped for pairs with ground-truth baseline under 5 cm, where the direction is ill-defined (2 cm in session 1; raised after the WP1 analysis, see below).
- Secondary metric: ATE RMSE after Sim(3) Umeyama alignment.

**Depth / 3D metrics** (`va4mr.metrics.depth`)
- Per-view median-scaled AbsRel and δ<1.25.
- **Group-consistent** AbsRel: one scale for the whole group. This exposes cross-view scale inconsistency that per-view metrics hide.
- Per-pixel 3D error: predicted world points are aligned to ground-truth back-projected points with one Sim(3). Pixels correspond, so no matching is needed. `pt_err_rel` divides the median error by the median ground-truth depth.

**Output:** clean-condition error distributions. These are used to set the WP4 failure thresholds.

**WP1 result (session 1, 192 clean groups, raw intrinsics):** VGGT is accurate on clean TUM. Over all groups the median errors are:

| Metric | Median |
|---|---|
| RRE | 0.48° |
| RTE | 2.7° |
| AUC@30 | 0.93 |
| ATE | 5 mm |
| depth AbsRel (group scale) | 4.0% |
| focal error | 2.3% |

No group has a pair rotation error above 5°. Ground-truth overlap already predicts the error strongly: ρ = −0.80 between `rre_mean` and the worst pairwise overlap, and −0.76 for `scale_spread`. Details are in the [implementation log](implementation_log.md).

Consequences for the WP4 failure labels:
- Don't use the *maximum* pairwise RTE. On short baselines (2–5 cm) it reaches 30–60° even when the reconstruction is fine. Use AUC@30 or mean/median RTE. The RTE baseline threshold is now 5 cm (`evaluate.py --min-baseline`).
- Report the 3D point error relative to the median scene depth (`pt_err_rel`), not in metres. In metres it mostly reflects how far away the scene is (fr3: 10 cm at the same relative accuracy).
- Clean data has almost no failures (7 of 192 groups with AUC@30 < 0.7), so the failure classes come from WP2, as planned.

## WP2: Controlled failure scenarios

Each scenario is a JSONL **manifest** (group id, sequence, timestamps, perturbation spec, seed). Manifests are generated on CPU, are reproducible and can be shared. Groups have 8 frames by default; 4 and 16 are optional. Every scenario includes clean control groups.

**Implementation** (11 Dec): `va4mr.data.perturb` applies perturbations when a group is loaded; `va4mr.data.scenarios` and `scripts/make_scenarios.py` sample the groups. Every random choice (view, angle, distractor frame) is drawn when the manifest is made and stored in it, so loading is deterministic. Each manifest gets a `.meta.json` with its arguments, counts and code version. The manifests are built on the GPU box at the start of session 2, where all sequences are downloaded.

- **Overlap:**
  - Measure covisibility instead of frame stride: re-project ground-truth depth of view i into view j with ground-truth poses, and count the fraction of pixels that land in the image and pass a depth check.
  - Candidates: fixed-stride groups at strides 1, 2, 3, 5, 8, 12, 20, 30 and 45 frames, starting every 15 frames.
  - Binned by the worst pair (`overlap_min`, the best predictor of error in WP1): ≥0.7, 0.4–0.7, 0.2–0.4, <0.2. Up to 10 groups per bin and sequence, drawn at random (rarest bin first), and no two groups share more than 2 frames.
  - On fr1_xyz, all four bins fill (134/87/95/103 candidates from low to high overlap); high overlap needs strides 1–3, low overlap strides 8–45.
  - Each group also records `overlap_best_min` (worst view's best partner), which is near zero when some view overlaps with no other view.
- **Base groups for blur and distractor:** 52 groups from the WP1 manifest, up to 10 per sequence, with no shared frames (fr1_room, fr2_desk, fr3_long_office_household 10 each, fr1_xyz 9, fr1_desk2 7, fr1_desk 6). Blur and distractor use the same bases, and each base appears unperturbed as a clean control.
- **Motion blur:**
  - Synthetic linear kernel with length {0, 5, 15, 30, 50} px at 640×480 and a random angle, applied in sRGB space (like ImageNet-C).
  - Applied to 1 view, or to all views (each with its own angle). The single view is never the reference view 0; the reference effect is studied with the distractor positions.
  - Within a base, only the length changes: the view and angles stay the same.
  - Stretch: real blur from fr1_desk/fr1_360, picked by variance of the Laplacian.
- **Distractor:**
  - Insert 1 image, so the model sees 9 views, of which the 8 true views are the clean control's:
    - (a) *unrelated*: a random frame from a small fr3 scene that looks nothing like the offices (`fr3_cabinet`, `fr3_structure_texture_far`, `fr3_nostructure_texture_far`);
    - (b) *hard*: a frame of the same sequence (same room, lighting and camera) at least 3 s from every group view, whose ground-truth overlap with every group view is below 0.05 in both directions. fr1_xyz has no such frame (best candidate: 0.57), so it gets no hard distractors.
  - Place it at position 0 (the reference) or in the middle (index 4); the same frame is used at both positions.
  - Metrics are computed on the true views only. The distractor's own scores are used for per-view detection (`is_distractor` in `views.csv`).
- **Size of the session-2 sweep:** about 1,140 groups (192 clean re-run, ≤ 240 overlap, 468 blur, ≤ 260 distractor), about 45 min of inference and evaluation on one GPU.

**WP2 result (session 2, 11 Dec, 1,100 groups):** details in the [implementation log](implementation_log.md).

| Scenario | Strongest level | Median AUC@30 (clean controls: 0.91) | Groups with AUC@30 < 0.7 |
|---|---|---|---|
| Overlap | worst pair < 0.2 | 0.92 | 3% |
| Blur, one view | 50 px | 0.82 | 12% |
| Blur, all views | 30 px / 50 px | 0.76 / 0.53 | 25% / 92% |
| Distractor in the middle | unrelated / hard | 0.91 / 0.91 | 4% / 9% |
| Distractor first (reference) | unrelated / hard | 0.35 / 0.67 | 94% / 55% |

- **Failure classes for WP3/WP4:** distractor at position 0, and all-view blur ≥ 30 px. Clean groups and the clean controls are the negatives.
- **Hidden failures exist:** with a distractor first, the poses break while the depth stays normal. 75% of the failing distractor groups keep their group AbsRel within the clean 90th percentile (blur: 14%). Proposed definition: AUC@30 < 0.7 with group AbsRel ≤ 6.5% (clean 90th percentile).
- **Overlap gives graded difficulty, not failures:** rotation error and scale spread grow as overlap falls (ρ = −0.70), but 8-view groups at strides ≤ 45 always keep a neighbour for every view. Added (11 Dec): an "isolated" set (`make_scenarios.py isolated`, strides 20–180, `overlap_best_min` < 0.1), run in GPU session 3: 24 groups, 9 failures, all of them fr1_room (9 of its 10 groups); the 10 fr3_long_office groups all succeed. Isolation alone does not break VGGT.
- Under blur the focal length breaks first (error 2% → 46% at 50 px on all views).
- Hard distractors exist for 22 of 52 bases (none in fr1_xyz and fr2_desk).

## WP3: Reliability scores

Higher score = more reliable. Each score is computed per view and per group.

| Priority | Score | Signal |
|---|---|---|
| Must | Confidence statistics | mean, median and 10% quantile of log-confidence, for depth and point heads |
| Must | Depth vs. point-map self-consistency | unproject predicted depth with predicted cameras, then compare with the separate point head |
| Must | Multi-view reprojection consistency | warp view i's predicted depth into view j, and take the fraction of pixels whose depths agree |
| Must | Epipolar check (course: L06–L09) | Sampson error of SIFT matches under the predicted relative pose, i.e. the inlier ratio |
| Should | Classical two-view reference (course: L07–L09) | angle between VGGT's relative pose and the course's normalised 8-point + RANSAC estimate from SIFT matches |
| Could | Reference/subset stability | spread of relative poses across reference-frame swaps or leave-one-out runs |

- **Baselines** to beat: random, and input-only heuristics (blur from variance of the Laplacian, SIFT match count).
- **Combination:** a training-free rank average. Optionally, a logistic regression fit on dev and reported on held-out sequences, clearly labelled as calibration.

**Implementation** (11 Dec, `va4mr.scores`, `scripts/compute_scores.py`): all must-haves, the two-view reference and the input-only baselines. Scores see only the prediction and the images. Columns keep their natural meaning; `GROUP_DIRECTIONS` / `VIEW_DIRECTIONS` give the orientation for WP4.

| Score | Columns (group; per view without the suffix) | Notes |
|---|---|---|
| Confidence | `dconf_*`, `pconf_*`: mean, median, q10 of log-confidence; `*_view_min` | |
| Depth vs. points | `dp_err_median` (relative to depth), `dp_agree` (< 5%), `dp_agree_view_min` | Scale-invariant |
| Multi-view | `mv_agree` (agreement among overlapping pixels, 5% depth tolerance), `mv_agree_view_min`, `mv_support_min` (worst view's best confirming partner) | Same projection code as the ground-truth covisibility |
| Epipolar | `epi_inlier` (Sampson < 3 px at model resolution, match-weighted), `epi_inlier_1px` / `_10px`, `epi_sampson` (median), `epi_inlier_view_min` | SIFT at model resolution, mutual NN + ratio 0.8, pairs with ≥ 15 matches |
| Two-view reference | `ref_rot_err`, `ref_trans_err` (median angle to the course pipeline's pose: normalised 8-point RANSAC, 1 px epipolar-line distance, E from F, cheirality, Sampson refinement), `ref_rot_err_view_max`; `ref5_rot_err`, `ref5_trans_err` (OpenCV 5-point RANSAC, for comparison) | Noise floor on fr1_xyz with ground-truth poses: 1.3° / 5.8° (8-point) vs. 1.7° / 6.9° (5-point); also rises with blur |
| Input-only | `in_sharpness_min` (log10 variance of the Laplacian), `in_matches_min` / `_mean` | Baselines |

- **Checks with the oracle on real fr1_xyz:** with ground-truth poses, 84% of matches are epipolar inliers at 3 px (median Sampson 0.9 px); 1° rotation noise drops it to 14% at 2 px, 2° to 5%. Multi-view agreement and the two-view reference degrade steadily with noise.
- **Known blind spot:** pose errors that move points along their epipolar lines (e.g. rotation about the vertical axis with a sideways baseline) barely change the epipolar score; the multi-view score still sees them.
- **8-point vs. 5-point reference** (fr1_xyz, 164 pairs, ground-truth poses): without refinement the 8-point pipeline is worse (median 1.8° rotation, 15° translation direction vs. 1.4° / 7.3°). The refinement brings it to 1.2° / 6.7°, but its tail stays heavier (90th percentile rotation 7° vs. 3.5°). Both are kept; WP4 reports which one separates failures better. The 8-point algorithm is degenerate for planar scenes (the rendered-plane test uses the 5-point columns).
- Runtime: about 2.5 s per 8-view group on one core (the 8-point RANSAC with refinement takes ~80 ms per pair).

**Results** (GPU session 3, 11 Dec, `results/wp3/`; details in the [log](implementation_log.md)): errors and scores for all 1,124 groups from the same predictions. Errors are byte-identical to session 2. Medians per scenario level:

| Level | Fail | `dconf_mean` | `epi_inlier` | `mv_support_min` | `ref_rot_err` |
|---|---|---|---|---|---|
| clean | 3% | 1.11 | 0.89 | 0.76 | 0.6° |
| overlap < 0.2 | 3% | 1.06 | 0.68 | 0.52 | 2.6° |
| isolated | 38% | 0.78 | 0.13 | 0.04 | 30° |
| blur, all views 50 px | 92% | 0.28 | 0.64 | 0.67 | 4.5° |
| distractor, unrelated | 49% | 0.19 | 0.54 | 0.00 | 2.0° |
| distractor, hard | 32% | 0.61 | 0.64 | 0.00 | 1.9° |

- All scores react to the failing levels. Whether they separate failed from successful groups within a level is WP4.
- `mv_support_min` is 0 for every distractor group: it detects the unconfirmed view, not the failure. The input-only sharpness drops with blur as much as the model scores.
- The 8-point reference has the lower floor on clean predictions (0.6° vs. 1.1° for the 5-point one).

## WP4: Failure-detection evaluation

- AUROC, AUPRC and Spearman ρ (score vs. error).
- Risk–coverage curves with AURC, compared against the ideal ranking (sorted by true error) and random.
- Everything per scenario and per score, at group level and per view (including distractor detection).
- Figures:
  - confidence, error and consistency maps for selected views;
  - failure-case gallery;
  - `.ply` point clouds to look at in MeshLab.

**Implementation and first results** (11 Dec; `va4mr.detection`, `scripts/evaluate_detection.py`, `scripts/plot_detection.py`, outputs in `results/wp4/`; full definitions and tables in the [log](implementation_log.md)):

- **Labels:** failure = AUC@30 < 0.7; hidden failure = failure with group AbsRel ≤ 6.5%.
- **Splits and pools:** numbers are reported on the held-out sequences. Pools are each scenario with its controls, plus all scenarios without the duplicated controls.
- **Intervals:** 95% cluster bootstrap over base groups.
- **Selection on dev:** per family, the best score on dev is the one reported. `combo_dev` = rank average of the selected model scores. A pre-specified combination and a dev-fitted logistic regression are reported alongside.

| Held-out | AUROC, failures | AUROC, hidden failures | Failure rate at 80% coverage |
|---|---|---|---|
| `combo_dev` | **0.94** [0.92, 0.96] | **0.94** [0.90, 0.97] | 5.1% |
| `epi_inlier_1px` | 0.92 | 0.91 | 5.5% |
| `pconf_median` | 0.90 | 0.90 | 7.0% |
| image only (`in_matches_min`) | 0.86 | 0.80 | 8.1% |
| random | 0.50 | 0.50 | 16.7% |

- **Beats the image-only baseline** by +0.08 [0.04, 0.11] (failures) and +0.14 [0.08, 0.19] (hidden failures). The gain comes from distractors (0.97 vs. 0.68) and hidden failures, not from blur (0.91 vs. 0.90), where the images alone already predict failure.
- **Per view:** the unconfirmed view (`mv_support`) is the distractor in 99.6% of the 114 held-out groups (chance 11%). VGGT's point-map confidence ranks a distractor in the reference position as the *most* confident view (98% of unrelated-first groups; never in the middle); its depth confidence does not.
- **Caveats:**
  - the isolated-view result is fr1_room against the other sequences;
  - clean and overlap have too few failures (5 and 4);
  - the pre-specified combination does no better than the baseline.

## π³ (after the VGGT pipeline works end to end)

- `Pi3.from_pretrained("yyfz233/Pi3")`. Outputs: camera-to-world poses (convert to world-to-camera), confidence logits (apply sigmoid), and local/global points.
- It gives no intrinsics: fit the focal length from the local points. Depth is the local point z.
- π³ is permutation-equivariant (no reference frame), which contrasts with VGGT in the distractor-at-position-0 experiments.

**Adapter** (11 Dec, branch `feature/pi3-adapter`, `va4mr.models.pi3_model`):
- **Code:** [github.com/yyfz/Pi3](https://github.com/yyfz/Pi3), pinned to commit `a65e87e`. The setup script clones it, because its packaging lists only the top-level package.
- **Licences** (checked 11 Dec):
  - **Code:** BSD 3-Clause, commercial use allowed.
  - **Weights `yyfz233/Pi3`:** the two official sources disagree. The [GitHub README](https://github.com/yyfz/Pi3) says CC BY-NC 4.0 (non-commercial: research and education). The [Hugging Face card](https://huggingface.co/yyfz233/Pi3) says BSD-2-Clause for academic use and asks commercial users to contact the authors.
  - **Code from CroCo:** π³'s RoPE file (`pi3/models/layers/pos_embed.py`) comes from Naver's CroCo and has its own header: CC BY-NC-SA 4.0, non-commercial.
  - **Pi3X:** CC BY-NC 4.0 on both pages. There is no commercially licensed π³ checkpoint.
  - **For this project:** both readings allow academic use. The report names the model, cites the paper and states that the weights are licensed for research and education.
- **Preprocessing:** π³'s own loader, replicated in memory: about 255,000 pixels, sides multiples of 14, LANCZOS, no crop. TUM 640×480 → 574×434. The model applies the ImageNet normalisation itself.
- **Intrinsics:** fx and fy fitted per view from the local points, by confidence-weighted least squares with the principal point at the centre (π³'s own helper does the same).
- **Depth and confidence:** depth = local z; confidence = sigmoid of the logits (one head, used for depth and points).
- **Gauge:** the world frame is kept as predicted; all metrics and scores are gauge-invariant.
- **Depth vs. point map:** π³ builds its world points from the local points and the poses. For π³ this score therefore measures only the pinhole misfit of the local points; for VGGT it compares two separate heads.
- **Image scores at model resolution:** matching runs on the images as the model sees them, i.e. 574×434 (LANCZOS) for π³ and 518×392 (bicubic) for VGGT. The input-only baseline and the epipolar scores therefore differ slightly between the two models, and the 1 px thresholds are about 10% tighter in angle for π³. Each model is compared with its own baseline.

**Question for session 4:** does a model without a reference frame avoid the distractor failure? For VGGT, an unrelated distractor fails 94% of groups in first position and 4% in the middle. In 98% of the first-position groups, the point head is more confident about the distractor than about any real view. `scripts/compare_models.py` puts the two models side by side: failure rates per level, the paired first-vs-middle counts, and confidence on the distractor.

**Answer (GPU session 4, 12 Dec): yes.**
- **Position:** π³'s failure rate does not depend on where the distractor is. Unrelated distractors: 2% first and 2% in the middle (VGGT 94% / 4%). Hard distractors: 9% / 9% (VGGT 55% / 9%). No base group fails in one position only.
- **Confidence:** π³ ranks the distractor as its least confident view in either position. VGGT's point head ranks it as the most confident view when it is first.
- **Blur:** π³ also fails less under strong blur.
- **Detection:** π³'s remaining failures are mostly blur and fr1_room, which the images alone predict. For π³, the image-only baseline (held-out AUROC 0.91) beats the model scores (combination 0.85).
- Details are in the implementation log (12 Dec).

## Schedule

Thursdays 10 and 17 Dec still have VAMR lectures (8:00–9:45, L13 visual-inertial fusion and L14 event-based vision) and exercises (12:15–13:45).

| Dates | Work | Gate |
|---|---|---|
| Tue 8 – Thu 10 Dec | WP1 foundations: deps, TUM loader, geometry, metrics, OracleModel, unit tests | Oracle check on real fr1_xyz gives zero error ✅ |
| Fri 11 – Sun 13 Dec | **GPU session 1** ([guide](gpu_session.md)): verify the VGGT adapter, clean baseline in both intrinsics modes, choose the mode; start WP2 manifests | **WP1 baseline numbers exist** ✅ (session 1 ran on 8 Dec; WP2 code and manifest generator ready 11 Dec) |
| Mon 14 – Tue 15 Dec | **GPU session 2** (`run_wp2_sweep.sh`): WP2 manifests and the full VGGT sweep | WP2 result tables in `results/wp2/` ✅ (session 2 ran on 11 Dec) |
| Wed 16 – Thu 17 Dec | WP3 must-have scores (incl. epipolar check), input-only baselines; **GPU session 3** (`run_wp3_scores.sh`) | ✅ Done early (11 Dec): scores for all 1,124 groups |
| Fri 18 Dec | WP4 first pass; π³ adapter; **report skeleton** (section headings, figure list, Method draft) | WP4 first pass ✅ done early (11 Dec) |
| Sat 19 – Sun 20 Dec | **GPU session 4**: π³ sweep (+ stability passes); finish WP4 | ✅ Done 12 Dec: π³ on all scenarios, WP4 for π³, VGGT vs. π³ comparison |
| **Mon 21 Dec** | **Experiment freeze.** Only figures and analysis from here. Commit manifests and result tables | |
| Tue 22 – Thu 24 Dec | Figures, 8-page report, supplementary, README "Reproducing the results", implementation log | **Team target: report + repo complete** |
| Fri 25 – Sat 26 Dec | Proofreading, reproduce from a fresh clone, fixes only. No new experiments. E-mail the report + repo link to the exercise assistants | **Hard cutoff: submitted by Sat 26 Dec** |
| From Sun 27 Dec | Exam preparation only. Written exam Thu 7 Jan 2027 (08:00–10:00) | |

**If behind schedule, cut in this order:** stability score → π³ → classical two-view reference → real-blur set → 16-frame groups.

**Never cut:**
- WP1;
- the overlap, blur and distractor scenarios;
- the must-have scores, including the epipolar check;
- AUROC and risk–coverage;
- the 8-page report and the reproduction instructions.

## Report outline

8 pages, self-contained (course requirement). Rough page budget, to be adjusted once results exist:

| Section | Pages | Content |
|---|---|---|
| Introduction | 0.75 | Problem: plausible-but-wrong reconstructions; question; contributions |
| Related work | 0.5 | Feed-forward geometry (DUSt3R, VGGT, π³); uncertainty and failure detection |
| Method | 2 | Data and metrics (WP1); failure scenarios (WP2); reliability scores (WP3), linked to the course algorithms |
| Experiments | 3.5 | Baseline table; error vs. scenario severity; detection table (AUROC/AURC per score and scenario); risk–coverage figure; qualitative failure figure |
| Discussion and limitations | 0.75 | When scores fail, TUM-only, a single model family |
| Conclusion | 0.25 | |

Budget about 4 figures and 2–3 tables in the main text. Everything else goes into the supplementary material: per-sequence tables, failure gallery and ablations such as group size, tolerances and thresholds.

## Reproducibility

The course requires all code and data needed to reproduce the reported results, with clear instructions. For us that means:

- **Data:** TUM RGB-D is public. `scripts/download_tum.sh` fetches the exact sequences, and the report lists them.
- **Groups:** the manifests that define every group, perturbation and seed are committed to a tracked `results/` folder (`outputs/` stays git-ignored).
- **Results:** the final `groups.csv` / `views.csv` and score tables behind every number in the report are also committed to `results/`. Prediction caches are too large for git; the instructions show how to regenerate them on a GPU.
- **Versions:**
  - pin the VGGT git commit in `pyproject.toml` and record the checkpoint name;
  - `run.json` records torch, GPU and runtime for each run.
- **One command per stage:** add `scripts/reproduce.sh` (manifests → inference → evaluation → scores → figures). Add a README section "Reproducing the results" that says which steps need a GPU and roughly how long they take.
- **Access for the assistants:** decide before submission whether to make the GitHub repo public, give the assistants access, or attach an archive.
- **Fresh-clone check:** on Fri 25 Dec, run everything from a fresh clone on a clean machine.

## Work split

Groups are 2–4 people. The interfaces (`GroupSpec` manifests, `Prediction` `.npz`, result CSVs) let work packages proceed in parallel. For example:

| Person | Main responsibility | Also |
|---|---|---|
| A | WP2 scenarios (overlap, blur, distractor manifests) and the GPU runs | vast.ai setup |
| B | WP3 scores (confidence, consistency, epipolar check) | input-only baselines |
| C | WP4 analysis and figures | report experiments section |
| all | report writing and review | each person reviews someone else's pull request |

With 2 people, merge A+B and C+report. WP1 (done by everyone together) is the shared base.

## Risks

- **Tight end:** only two days between the team target and the hard cutoff.
  - Write the report alongside the experiments (Method draft from 18 Dec), and keep the 21 Dec freeze strict.
  - Ask the assistants early (OLAT forum) whether a custom topic needs anything beyond the report, such as a proposal or a presentation.
- **GPU box setup:** if the repo is private, `rsync` the working tree up (without `data/` and `outputs/`) and download TUM on the instance with wget.
- **Local disk:** keep only 1–2 small sequences locally. Full-resolution prediction caches (about 20 MB per 8-frame group in fp16) stay on the GPU box.
- **Failure labels:** VGGT almost never fails on clean TUM, so the failure classes come from WP2. Session 2 confirmed two strong ones (distractor first, all-view blur ≥ 30 px); the overlap scenario mostly gives graded errors. The per-scenario breakdown matters, and the hard-distractor set is small (22 bases).
