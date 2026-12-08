# GPU session guide (vast.ai)

How to run model inference on a rented GPU. Session 1 produces the **WP1 baseline**: VGGT on clean TUM groups, evaluated against ground truth.

**Time:** about 1 hour in total (setup ~15 min, run ~30 min, copying back ~5 min).

## Session 1 at a glance

| Step | Where | Command / action |
|---|---|---|
| 0 | laptop | Push the branch you want to run |
| 1 | vast.ai | Rent a 24 GB GPU with ≥ 60 GB disk |
| 2 | box | `git clone` the branch |
| 3 | box | `bash scripts/vast_setup.sh` |
| 4 | box | `bash scripts/run_wp1_baseline.sh` |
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

- **GPU:** 1× RTX 3090, RTX 4090, A5000 or better, with **≥ 24 GB VRAM**. VGGT-1B with 8 views needs far less, but 24 GB leaves room for 16-view groups and π³ later.
- **Template:** PyTorch, with CUDA 12 and PyTorch ≥ 2.3.
- **Disk:** **≥ 60 GB**. That covers the checkpoint (5 GB), six TUM sequences (~6 GB), predictions for both runs (~10 GB) and the pip cache.
- **Network:** ≥ 500 Mbit/s down. About 11 GB of data and weights get downloaded.

Billing runs per hour from start to **destroy**; a stopped instance still pays for storage.

## 2. Connect and get the code

Copy the SSH command from the instance's *Connect* button. It looks like this:

```bash
ssh -p <PORT> root@<HOST>
```

vast.ai sessions usually start inside `tmux`, so a dropped connection does not stop a running job (reconnect, then `tmux attach`). If the prompt is not inside tmux, start one first:

```bash
tmux new -s wp1
```

Then clone the branch:

```bash
cd /workspace && git clone -b feature/wp1-baseline https://github.com/trueyannik/va4mr-feedforwardmodels.git && cd va4mr-feedforwardmodels
```

## 3. Set up (~15 min)

```bash
bash scripts/vast_setup.sh
```

The script:
- installs the missing system libraries (git, curl, tmux, and libGL/glib for OpenCV);
- runs `pip install -e ".[model,dev]"`, which installs VGGT pinned to a fixed commit;
- checks that PyTorch sees the GPU;
- downloads the six WP1 sequences (5.3 GB) into `data/tum_rgbd/`.

## 4. Run the WP1 baseline (~30 min)

```bash
bash scripts/run_wp1_baseline.sh
```

| Stage | What happens | Fails if |
|---|---|---|
| 1. Tests | All unit tests. Then on the GPU: our preprocessing must match VGGT's `load_and_preprocess_images` exactly, and one fr1_xyz group must stay within loose error bounds (RRE < 5°, RTE < 30°). The first model load downloads the 5 GB checkpoint | A pose convention, resolution or intrinsics bug |
| 2. Manifest | Clean groups: 8 views, stride 10 frames (0.33 s), a new group every 40 frames, ~200 groups over 6 sequences, with ground-truth overlap per group → `results/manifests/wp1_clean.jsonl` | Missing data |
| 3. Inference + evaluation | Runs twice: **undistorted** (fr1/fr2 undistorted, calibrated K) and **raw** (raw fr1/fr2 images, ROS default K, as TUM recommends; the default since session 1) → `results/wp1_baseline/vggt_{undistorted,raw}/` | |
| 4. Comparison | Median of each metric per sequence, both modes side by side | |

The script stops at the first failure, and the whole output is logged to `results/wp1_baseline/session.log`. It is safe to re-run: finished predictions are skipped.

## 5. Check the numbers

The comparison at the end of step 4 prints one table per metric. It can be shown again at any time:

```bash
python3 scripts/compare_eval.py results/wp1_baseline/vggt_undistorted results/wp1_baseline/vggt_raw
```

- **Sanity:** fr1_xyz is the easiest sequence and should have the lowest errors. A translation error (`rte_mean`) near 90° or more for every sequence points to a convention bug, not a model failure.
- **Control:** the fr3 rows must be (almost) identical in both modes, because fr3 images are already undistorted.
- **Intrinsics decision:** for fr1/fr2, compare `focal_err`, `rre_mean`, `rte_mean`, `abs_rel` and `pt_err_median` between the two modes. Use the mode with clearly lower errors for the rest of the project. If the difference is negligible, use **raw**, which is TUM's recommendation and needs no extra processing. Record the decision in the implementation log.

## 6. Copy the results back (laptop)

`results/` is small (manifests, CSV tables, `run.json`, log) and is meant to be committed. Run this on the laptop, from the repo root:

```bash
rsync -avz -e "ssh -p <PORT>" root@<HOST>:/workspace/va4mr-feedforwardmodels/results/ results/
```

The predictions in `outputs/preds/` stay on the box. Re-running inference takes minutes, so they are regenerated whenever a later session needs them.

## 7. Destroy the instance

On the vast.ai console, click **Destroy**, not *Stop*. Then commit `results/` on the laptop and add the numbers to the implementation log.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ImportError: libGL.so.1` | `apt-get install -y libgl1 libglib2.0-0` (the setup script normally does this) |
| `pip` says *externally-managed-environment* | `python3 -m venv --system-site-packages .venv && source .venv/bin/activate`, then re-run the setup |
| Checkpoint download is slow or fails | Download it separately with `huggingface-cli download facebook/VGGT-1B model.safetensors config.json`, then re-run |
| `CUDA out of memory` | Should not happen with 8 views on 24 GB. Check `nvidia-smi` for other processes, or rent a larger GPU |
| `test_vggt_on_fr1_xyz` fails | Don't run the full baseline. Copy `results/wp1_baseline/session.log` back; the printed metrics show what is off |
| Connection dropped | Reconnect and `tmux attach`. If the job stopped, re-run `bash scripts/run_wp1_baseline.sh`; finished work is skipped |
