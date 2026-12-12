# GPU session guide (vast.ai)

How to run model inference on a rented GPU. Every session follows the same steps; only the run script in step 4 changes.

| Session | Run script | Produces | Time | Disk | Status |
|---|---|---|---|---|---|
| 1 | `scripts/run_wp1_baseline.sh` | WP1 baseline: VGGT on clean TUM groups, both intrinsics modes | ~1 h | ≥ 60 GB | Done (8 Dec) |
| 2 | `scripts/run_wp2_sweep.sh` | WP2 sweep: VGGT on the overlap, blur and distractor scenarios, plus the WP1 groups again with the updated metrics | ~1.5 h | **≥ 80 GB** | Done (11 Dec, 50 min run) |
| 3 | `scripts/run_wp3_scores.sh` | WP3: VGGT on all scenarios again (plus the new isolated-overlap set), errors and reliability scores from the same predictions | ~1.5 h | **≥ 80 GB** | Done (11 Dec, 58 min run) |
| 4 | `scripts/run_pi3_sweep.sh` | π³ on the same groups: errors, scores, WP4 detection and the VGGT vs. π³ comparison (distractor position) | ~1.5 h | **≥ 80 GB** | Done (12 Dec, 40 min inference; stage 6 finished on the laptop) |

## At a glance

| Step | Where | Command / action |
|---|---|---|
| 0 | laptop | Push the branch you want to run |
| 1 | vast.ai | Rent a 24 GB GPU with enough disk (table above) |
| 2 | box | `git clone` the branch |
| 3 | box | `bash scripts/vast_setup.sh` |
| 4 | box | the session's run script |
| 5 | box | Check the numbers |
| 6 | laptop | `rsync` `results/` back and commit it |
| 7 | vast.ai | **Destroy** the instance |

## 0. Before the session (laptop)

The box clones the code from GitHub, so everything it should run must be pushed:

```bash
git push
```

The repository is public, so the box needs no GitHub credentials. Don't forward your SSH agent (`ssh -A`) to a rented machine: its owner has root access.

## 1. Rent an instance

On [vast.ai](https://cloud.vast.ai/create/):

- **GPU:** 1× RTX 3090, RTX 4090, A5000 or better, with **≥ 24 GB VRAM**. VGGT-1B with 8–9 views needs far less, but 24 GB leaves room for 16-view groups and π³ later.
- **Template:** PyTorch, with CUDA 12 and PyTorch ≥ 2.3.
- **Disk:** see the table above. Session 2 keeps predictions for about 1,140 groups (~26 MB each, ~30 GB), plus the checkpoint (5 GB), the TUM data (6.5 GB) and the pip cache. In session 1, a 64 GB instance had 58 GB free after setup.
- **Network:** ≥ 500 Mbit/s down. About 12 GB of data and weights get downloaded.

Billing runs per hour from start to **destroy**; a stopped instance still pays for storage.

## 2. Connect and get the code

Copy the SSH command from the instance's *Connect* button. It looks like this:

```bash
ssh -p <PORT> root@<HOST>
```

vast.ai sessions usually start inside `tmux`, so a dropped connection does not stop a running job (reconnect, then `tmux attach`). If the prompt is not inside tmux, start one first:

```bash
tmux new -s gpu
```

Then clone the branch to run (session 4: `feature/pi3-adapter`, or `main` once it is merged):

```bash
cd /workspace && git clone -b feature/pi3-adapter https://github.com/trueyannik/va4mr-feedforwardmodels.git && cd va4mr-feedforwardmodels
```

## 3. Set up (~15 min)

```bash
bash scripts/vast_setup.sh
```

The script:
- installs the missing system libraries (git, curl, tmux, and libGL/glib for OpenCV);
- runs `pip install -e ".[model,dev]"`, which installs VGGT pinned to a fixed commit;
- checks that PyTorch sees the GPU;
- downloads the six evaluation sequences and the three fr3 scenes used as unrelated distractors (6.5 GB) into `data/tum_rgbd/`.

## 4. Run

All run scripts stop at the first failure, log everything to `session.log` in their results folder, and are safe to re-run: finished manifests and predictions are skipped.

### Session 4: π³ sweep (~1 h)

```bash
bash scripts/run_pi3_sweep.sh
```

The setup script now also clones the π³ code at a fixed commit into `third_party/Pi3` and puts it on the Python path (π³'s own packaging lists only its top-level package). The weights (`yyfz233/Pi3`, 3.8 GB, research and academic use only; see the plan's π³ section) download on first use. π³ prints "cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead" on import: expected, the plain-PyTorch version is used.

| Stage | What happens | Fails if |
|---|---|---|
| 1. Tests | All unit tests plus the real VGGT and π³ tests: π³'s preprocessing identical to its own loader, an fr1_xyz group within loose bounds, the pinhole fit of its local points, **permutation equivariance** (reversed input order → same relative poses, < 1°), and a 9-view group with a distractor | A convention bug, or π³ is not order-independent |
| 2. Data | Downloads anything missing | |
| 3. Manifests | The committed manifests of sessions 1–3, unchanged | One is missing |
| 4. Per scenario | π³ inference → errors → scores → `results/pi3/pi3_<scenario>/` | |
| 5. Tables | Errors and score medians per scenario level | |
| 6. WP4 and comparison | `results/pi3/wp4/` (π³ with its own dev selection), `results/pi3/wp4_vggt_selection/` (VGGT's selected scores), `results/pi3/compare/` (VGGT vs. π³) | |

### Session 3: WP3 scores (~1 h)

```bash
bash scripts/run_wp3_scores.sh
```

| Stage | What happens | Fails if |
|---|---|---|
| 1. Tests | As in session 2 | A convention bug |
| 2. Data | Downloads anything missing | |
| 3. Manifests | Reuses the committed WP1/WP2 manifests. Builds `results/manifests/wp2_isolated.jsonl` if missing: fixed-stride groups at strides 20–180 in which some view overlaps no other view (`overlap_best_min` < 0.1), up to 10 per sequence. Prints the candidates per sequence; fr1_xyz has none | A committed manifest is missing |
| 4. Per scenario | Inference → `evaluate.py` (errors) → `compute_scores.py` (reliability scores, all CPU cores, a few minutes) → `results/wp3/vggt_<scenario>/` with `groups.csv`, `views.csv`, `scores_groups.csv`, `scores_views.csv`. An empty manifest (no isolated groups at all) is skipped | |
| 5. Tables | Errors and score medians per scenario level | |

Errors and scores come from the same predictions, so WP4 can join them on `group_id` (and `view`). Session 2's `results/wp2/` stays as the WP2 record.

### Session 2: WP2 sweep (~1 h)

```bash
bash scripts/run_wp2_sweep.sh
```

| Stage | What happens | Fails if |
|---|---|---|
| 1. Tests | All unit tests, then the real VGGT tests: preprocessing identical to VGGT's loader, one clean fr1_xyz group within loose bounds, and one blurred 9-view group with a distractor | A convention bug, or perturbed groups don't run |
| 2. Data | Downloads anything `vast_setup.sh` did not (skips existing sequences) | |
| 3. Manifests (CPU, ~5 min) | `make_scenarios.py` writes `results/manifests/wp2_{overlap,blur,distractor}.jsonl`, each with a `.meta.json` (arguments, counts per bin, code version). **Overlap:** fixed-stride candidates at strides 1–45 frames, binned by worst-pair ground-truth overlap (< 0.2, 0.2–0.4, 0.4–0.7, ≥ 0.7), up to 10 groups per bin and sequence. **Blur and distractor:** the same 52 base groups from the WP1 manifest (no shared frames), each with a clean control. Blur: 5/15/30/50 px on one non-reference view or on all views. Distractor: one unrelated fr3 frame, or a frame of the same sequence that no group view sees ("hard"), inserted first or in the middle | Missing data |
| 4. Inference + evaluation | Raw intrinsics (the default since session 1). `clean` re-runs the WP1 manifest with the new metrics (`pt_err_rel`, 5 cm RTE baseline) → `results/wp2/vggt_{clean,overlap,blur,distractor}/` | |
| 5. Tables | Median errors per scenario level (`scenario_table.py`) | |

### Session 1: WP1 baseline (done)

```bash
bash scripts/run_wp1_baseline.sh
```

Tests → manifest of 192 clean groups (`results/manifests/wp1_clean.jsonl`) → inference and evaluation in both intrinsics modes (`results/wp1_baseline/vggt_{undistorted,raw}/`) → side-by-side comparison. The results and the intrinsics decision are in the [implementation log](implementation_log.md).

## 5. Check the numbers

The tables at the end of the run can be printed again at any time (on the box or, after step 6, on the laptop):

```bash
# session 3: errors, then score medians, per scenario level
python3 scripts/scenario_table.py results/wp3/vggt_*
# session 2
python3 scripts/scenario_table.py results/wp2/vggt_clean results/wp2/vggt_overlap results/wp2/vggt_blur results/wp2/vggt_distractor
```

Session 3 against session 2 (errors per sequence, side by side):

```bash
python3 scripts/compare_eval.py results/wp2/vggt_clean results/wp3/vggt_clean
```

Session 4:
- **Tests:** the permutation test (reversed input order → relative poses within 1°) and the fr1_xyz test (pinhole misfit of the local points < 5%) must pass. pytest captures their printed values; run `pytest -s tests/test_pi3.py` to see them.
- **Clean π³ vs. clean VGGT:** similar accuracy on clean groups is expected (both are state of the art). A much worse π³ points to an adapter bug (intrinsics fit, pose direction).
- **The question:** in the comparison table, does π³'s failure rate with a distractor depend on its position? VGGT: 94% (first) vs. 4% (middle) for unrelated distractors.

Session 3:
- **Errors match session 2:** `results/wp3/vggt_<scenario>/groups.csv` should reproduce `results/wp2/` up to GPU nondeterminism (session 2: ≤ 0.03° RRE between boxes).
- **Isolated set:** how many groups each sequence produced. If almost none, note it; the hard-distractor groups are the fallback (an unseen frame of the same room with a known pose).
- **Scores react:** in the score table, the failing levels (distractor first, all-view blur ≥ 30 px) should show lower `epi_inlier` / `mv_agree` and higher `ref_rot_err` than their clean controls. The input-only columns (`in_matches_min`, `in_sharpness_min`) drop with blur by construction.

Session 2:
- **Clean re-run vs. WP1:** `results/wp2/vggt_clean` must reproduce the WP1 raw medians (RRE 0.48°, AUC@30 0.93, AbsRel 4.0%) up to GPU nondeterminism. RTE will be lower: pairs under 5 cm no longer count. A large difference means the setup changed, not the model.
- **Manifests:** the step 3 output lists candidates and selected groups per overlap bin and sequence, and the bases without a hard distractor. fr1_xyz has none (the camera always sees the same desk). If most sequences have none, see troubleshooting.
- **Plausibility:** errors should grow as overlap falls and as blur gets longer, and the clean controls (`blur_px` 0, distractor kind `none`) should match the clean run. If blurring all views by 50 px changes nothing, check that the perturbation was applied (`blur_px` in `views.csv`).

Session 1:
- **Sanity:** fr1_xyz is the easiest sequence and should have the lowest errors. A translation error (`rte_mean`) near 90° or more for every sequence points to a convention bug, not a model failure.
- **Control:** the fr3 rows must be (almost) identical in both modes, because fr3 images are already undistorted.

## 6. Copy the results back (laptop)

`results/` is small (manifests, CSV tables, `run.json`, `eval.json`, log) and is meant to be committed. Run this on the laptop, from the repo root:

```bash
rsync -avz -e "ssh -p <PORT>" root@<HOST>:/workspace/va4mr-feedforwardmodels/results/ results/
```

The predictions in `outputs/preds/` stay on the box. Re-running inference takes minutes, so they are regenerated whenever a later session needs them. To develop the WP3 scores on the laptop, copy back only the predictions of one dev sequence. Check the size first (`du -ch outputs/preds/*/fr1_desk_* | tail -1` on the box), then:

```bash
rsync -avz -e "ssh -p <PORT>" --include='*/' --include='fr1_desk_*' --include='run.json' --exclude='*' \
    root@<HOST>:/workspace/va4mr-feedforwardmodels/outputs/preds/ outputs/preds/
```

## 7. Destroy the instance

On the vast.ai console, click **Destroy**, not *Stop*. Then commit `results/` on the laptop and add the numbers to the implementation log.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ImportError: libGL.so.1` | `apt-get install -y libgl1 libglib2.0-0` (the setup script normally does this) |
| `pip` says *externally-managed-environment* | `python3 -m venv --system-site-packages .venv && source .venv/bin/activate`, then re-run the setup |
| Checkpoint download is slow or fails | Download it separately with `huggingface-cli download facebook/VGGT-1B model.safetensors config.json`, then re-run |
| `CUDA out of memory` | Should not happen with 8–9 views on 24 GB. Check `nvidia-smi` for other processes, or rent a larger GPU |
| `test_vggt_on_fr1_xyz` or `test_vggt_on_perturbed_group` fails | Don't run the sweep. Copy the `session.log` back; the printed metrics show what is off |
| Most bases have no hard distractor | Delete `results/manifests/wp2_distractor.jsonl` and its `.meta.json`, relax the threshold (`make_scenarios.py distractor ... --max-overlap 0.1`), and note it in the implementation log. Then re-run the script; finished work is skipped |
| `rsync -e ssh -p <PORT>` fails | Quote the ssh command: `-e "ssh -p <PORT>"` |
| Connection dropped | Reconnect and `tmux attach`. If the job stopped, re-run the script; finished work is skipped |
| `TypeError: 'float' object is not subscriptable` in `evaluate_detection.py` | scikit-learn ≥ 1.10 changed `LogisticRegressionCV`; fixed on 12 Dec. Stage 6 needs only the CSVs in `results/`, so it can also run on the laptop |
