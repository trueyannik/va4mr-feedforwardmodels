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

Where possible, the method builds on algorithms from the lectures. This makes the report fit the course and gives classical, training-free reference checks for a learned model:

| Our component | Lecture |
|---|---|
| Camera model, intrinsics, (un)distortion, (un)projection | L02 Image formation, L03 Camera calibration |
| SIFT matching for the epipolar check and input-only baseline | L05–L06 Point feature detectors |
| Epipolar constraint, essential matrix, Sampson error | L07–L08 Multiple-view geometry 1–2 |
| RANSAC (robust essential matrix / relative pose) | L09 Multiple-view geometry 3 |
| Sim(3)/Umeyama alignment, reprojection consistency | L10 Multiple-view geometry 4 (BA) |
| VGGT / π³ as learned multi-view geometry | L12b Deep learning |

Because of this, the **epipolar check is promoted from "Should" to "Must"** in WP3. It is cheap (OpenCV SIFT + `findEssentialMat` with RANSAC), and it connects the project to the core of the course.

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
- RTE is skipped for pairs with ground-truth baseline under 2 cm, where the direction is ill-defined.
- Secondary metric: ATE RMSE after Sim(3) Umeyama alignment.

**Depth / 3D metrics** (`va4mr.metrics.depth`)
- Per-view median-scaled AbsRel and δ<1.25.
- **Group-consistent** AbsRel: one scale for the whole group. This exposes cross-view scale inconsistency that per-view metrics hide.
- Per-pixel 3D error: predicted world points are aligned to ground-truth back-projected points with one Sim(3). Pixels correspond, so no matching is needed.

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
- Don't use the *maximum* pairwise RTE. On short baselines (2–5 cm) it reaches 30–60° even when the reconstruction is fine. Use AUC@30, mean/median RTE, or raise the RTE baseline threshold to about 5 cm.
- Report the 3D point error relative to the median scene depth, not in metres. In metres it mostly reflects how far away the scene is (fr3: 10 cm at the same relative accuracy).
- Clean data has almost no failures (7 of 192 groups with AUC@30 < 0.7), so the failure classes come from WP2, as planned.

## WP2: Controlled failure scenarios

Each scenario is a JSONL **manifest** (group id, sequence, timestamps, perturbation spec, seed). Manifests are generated on CPU, are reproducible and can be shared. Groups have 8 frames by default; 4 and 16 are optional. Every scenario includes clean control groups.

- **Overlap:**
  - Measure covisibility instead of frame stride: re-project ground-truth depth of view i into view j with ground-truth poses, and count the fraction of pixels that land in the image and pass a depth check.
  - Sample groups into overlap bins: ≥0.7, 0.4–0.7, 0.2–0.4, <0.2.
- **Motion blur:**
  - Synthetic linear kernel with length {0, 5, 15, 30, 50} px and a random angle.
  - Applied to 1 view, or to all views.
  - Stretch: real blur from fr1_desk/fr1_360, picked by variance of the Laplacian.
- **Distractor:**
  - Insert 1 image from (a) an unrelated scene (fr3 into an fr1 group) or (b) the same office far away in time ("hard", from fr1_room).
  - Place it at position 0 (the reference) or in the middle.
  - Metrics are computed on the true views only. The distractor's own scores are used for per-view detection.

## WP3: Reliability scores

Higher score = more reliable. Each score is computed per view and per group.

| Priority | Score | Signal |
|---|---|---|
| Must | Confidence statistics | mean, median and 10% quantile of log-confidence, for depth and point heads |
| Must | Depth vs. point-map self-consistency | unproject predicted depth with predicted cameras, then compare with the separate point head |
| Must | Multi-view reprojection consistency | warp view i's predicted depth into view j, and take the fraction of pixels whose depths agree |
| Must | Epipolar check (course: L06–L09) | Sampson error of SIFT matches under the predicted relative pose, i.e. the inlier ratio |
| Should | Classical two-view reference (course: L08–L09) | angle between VGGT's relative pose and a SIFT + RANSAC essential-matrix estimate |
| Could | Reference/subset stability | spread of relative poses across reference-frame swaps or leave-one-out runs |

- **Baselines** to beat: random, and input-only heuristics (blur from variance of the Laplacian, SIFT match count).
- **Combination:** a training-free rank average. Optionally, a logistic regression fit on dev and reported on held-out sequences, clearly labelled as calibration.

## WP4: Failure-detection evaluation

- AUROC, AUPRC and Spearman ρ (score vs. error).
- Risk–coverage curves with AURC, compared against the ideal ranking (sorted by true error) and random.
- Everything per scenario and per score, at group level and per view (including distractor detection).
- Figures:
  - confidence, error and consistency maps for selected views;
  - failure-case gallery;
  - `.ply` point clouds to look at in MeshLab.

## π³ (after the VGGT pipeline works end to end)

- `Pi3.from_pretrained("yyfz233/Pi3")`. Outputs: camera-to-world poses (convert to world-to-camera), confidence logits (apply sigmoid), and local/global points.
- It gives no intrinsics: fit the focal length from the local points. Depth is the local point z.
- π³ is permutation-equivariant (no reference frame), which contrasts with VGGT in the distractor-at-position-0 experiments.

## Schedule

Thursdays 10 and 17 Dec still have VAMR lectures (8:00–9:45, L13 visual-inertial fusion and L14 event-based vision) and exercises (12:15–13:45).

| Dates | Work | Gate |
|---|---|---|
| Tue 8 – Thu 10 Dec | WP1 foundations: deps, TUM loader, geometry, metrics, OracleModel, unit tests | Oracle check on real fr1_xyz gives zero error ✅ |
| Fri 11 – Sun 13 Dec | **GPU session 1** ([guide](gpu_session.md)): verify the VGGT adapter, clean baseline in both intrinsics modes, choose the mode; start WP2 manifests | **WP1 baseline numbers exist** |
| Mon 14 – Tue 15 Dec | WP2 manifests; **GPU session 2**: full VGGT sweep | All scenario predictions cached |
| Wed 16 – Thu 17 Dec | WP3 must-have scores (incl. epipolar check), input-only baselines | Scores for all groups |
| Fri 18 Dec | WP4 first pass; π³ adapter; **report skeleton** (section headings, figure list, Method draft) | |
| Sat 19 – Sun 20 Dec | **GPU session 3**: π³ sweep (+ stability passes); finish WP4 | |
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
- **Failure labels:** if VGGT almost never fails on clean TUM, the failure classes come mostly from WP2. That is intended, but means the per-scenario breakdown matters.
