"""Does the number of images in a group change how often VGGT and π³ fail?

Every base group of the WP2 blur and distractor scenarios (8 images over 70 frames) is run
with 4, 8, 16 and 32 images. The time span stays (almost) the same, only the density
changes: 8 images have 7 gaps, so filling them gives 15 and 29, and the last images lie just
outside. The span is 70 frames for 4 and 8 images, 75 for 16 and 78 for 32. The sets are
nested, and the main error is always measured on the same 4 images, so the sizes can be
compared directly.

Conditions (distractors and blur directions come from the WP2 manifests; there is always
one distractor, whatever the group size):
    clean             no change
    unrelated_first   an image of another scene is inserted in first position
    unrelated_middle  the same image is inserted in the middle
    same_room_first   an image of the same room without overlap in first position (22 groups)
    blur_30           30 px blur added to every image

Both models run in float32. The committed results were computed on an Apple M2 Pro (MPS).
With 8 images the runs repeat groups of WP3 and session 4 (RTX 4090, bf16), and the summary
reports how well the two agree.

Every result is saved at once. The run can be stopped at any time (Ctrl+C), and the same
command continues where it stopped.

    python scripts/run_group_size.py --summary                      # tables from the committed runs
    python scripts/run_group_size.py --check --out outputs/group_size   # one large group per model
    python scripts/run_group_size.py --out outputs/group_size           # all 1,840 runs, several hours

π³ needs its code in ``third_party/Pi3`` (cloned by ``scripts/vast_setup.sh``). Without it
only VGGT is run.

Writes ``runs.csv`` (one row per run), ``summary.csv`` and, if something went wrong,
``errors.txt`` to ``--out`` (default ``results/group_size``).
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import signal
import sys
import time
import traceback
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from va4mr.data.groups import GroupSpec, SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT

PI3_CODE = Path("third_party/Pi3")
STAGES = [("vggt", [4, 8, 16]), ("pi3", [4, 8, 16]), ("vggt", [32]), ("pi3", [32])]
CONDITIONS = ["clean", "unrelated_first", "unrelated_middle", "same_room_first", "blur_30"]
SHARED = [0, 2, 5, 7]  # the 4 of the 8 base images that are in every set
BLUR_PX = 30.0
FAIL_AUC = 0.7  # same definition as WP4
WORKERS = 2  # CPU processes for errors and scores, while the GPU runs the next group
MAX_WAITING = 3  # finished predictions kept in memory at most
KEY = ["model", "size", "condition", "base_group"]
SCORES = ["epi_inlier_1px", "pconf_median", "dconf_median", "mv_support_min", "in_matches_min", "in_matches_mean"]
FIELDS = [*KEY, "sequence", "auc30", "rre_mean", "rte_median", "abs_rel_group", "auc30_all", "abs_rel_all",
          *SCORES, "distractor_lowest_support", "gpu_seconds"]


# -- groups ---------------------------------------------------------------------------------


def frame_offsets(size: int, frames_left: int) -> list[int]:
    """Frame numbers of the images, relative to the first base image. Every set contains the smaller ones.

    Sets of 16 and 32 reach 5 and 8 frames past the last base image, or before the first one
    if the sequence ends too early (``frames_left``: frames after the first base image).
    """
    if size == 4:
        return [10 * k for k in SHARED]
    step = {8: 10.0, 16: 5.0, 32: 2.5}[size]
    offsets = [int(k * step + 0.5) for k in range(size)]
    if frames_left < 78:  # the same rule for every size keeps the sets nested
        offsets = sorted(70 - o for o in offsets)
    return offsets


def build_group(base, condition: str, size: int, wp2: dict, seqs):
    """GroupSpec for one run, and the timestamps of the 4 shared images."""
    seq = seqs[base.sequence]
    first = seq.index_of(base.timestamps[0])
    if [seq.index_of(t) - first for t in base.timestamps] != [10 * k for k in range(8)]:
        raise ValueError(f"{base.group_id}: expected 8 images, 10 frames apart")
    offsets = frame_offsets(size, len(seq) - 1 - first)
    if first + offsets[0] < 0 or first + offsets[-1] >= len(seq):
        raise ValueError(f"{base.group_id}: the sequence is too short for {size} images")
    name = base.info["base_group"]
    perturbation = None
    if condition.endswith(("first", "middle")):
        kind = "hard" if condition.startswith("same_room") else "unrelated"
        position = 0 if condition.endswith("first") else size // 2
        perturbation = {**wp2[f"{name}__distr_{kind}_first"].perturbation, "position": position}
    elif condition == "blur_30":
        # the 8 base images keep their WP2 blur directions, the images in between get random ones
        angles = np.random.default_rng(zlib.crc32(name.encode())).uniform(0, 180, 91)  # frames -10 to 80
        angles[10:81:10] = [*wp2[f"{name}__blur_all_30"].perturbation["angle_deg"]]
        perturbation = {"type": "blur", "length_px": BLUR_PX, "views": list(range(size)),
                        "angle_deg": [round(float(angles[o + 10]), 2) for o in offsets]}
    spec = GroupSpec(
        group_id=f"{name}__{condition}_n{size}",
        sequence=base.sequence,
        timestamps=[seq.frames[first + o].timestamp for o in offsets],
        scenario="group_size",
        perturbation=perturbation,
        info={"base_group": name},
    )
    return spec, [base.timestamps[k] for k in SHARED]


# -- errors and scores (CPU processes) ---------------------------------------------------------


def start_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    import cv2

    cv2.setNumThreads(1)


def score_run(pred, group, shared: list[float]) -> dict:
    """Errors on the 4 shared images and on all images, and the reliability scores."""
    from va4mr.evaluation import evaluate_group
    from va4mr.scores import compute_scores

    in_shared = [not v["is_distractor"] and any(abs(v["timestamp"] - t) < 1e-4 for t in shared) for v in group.view_info]
    if sum(in_shared) != 4:
        raise ValueError(f"{group.spec.group_id}: found {sum(in_shared)} of the 4 shared images")
    main, _ = evaluate_group(pred, replace(group, eval_mask=np.array(in_shared)))
    full, _ = evaluate_group(pred, group)
    scores, views = compute_scores(pred, group.images)
    distractor = [k for k, v in enumerate(group.view_info) if v["is_distractor"]]
    support = np.array([v["mv_support"] for v in views])
    found = "" if not distractor else bool(support[distractor[0]] < np.delete(support, distractor[0]).min())
    return {
        **{c: main[c] for c in ("auc30", "rre_mean", "rte_median", "abs_rel_group")},
        "auc30_all": full["auc30"],
        "abs_rel_all": full["abs_rel_group"],
        **{c: scores[c] for c in SCORES},
        "distractor_lowest_support": found,
    }


# -- model ------------------------------------------------------------------------------------


def load_model(name: str, device: str):
    import torch

    if name == "vggt":
        from va4mr.models.vggt_model import VGGTModel

        return VGGTModel(device=device, dtype=torch.float32)
    sys.path.insert(0, str(PI3_CODE))
    from va4mr.models.pi3_model import Pi3Model

    model = Pi3Model(device=device, dtype=torch.float32)
    if device == "mps":  # the adapter converts the outputs to float64, which MPS does not have: hand them over on the CPU
        network = model.model
        model.model = lambda images: {k: v.cpu() if torch.is_tensor(v) else v for k, v in network(images).items()}
    return model


def free_memory() -> None:
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# -- run --------------------------------------------------------------------------------------


def read_runs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=FIELDS)


def run_stage(model_name: str, jobs: list, args, wp2: dict, seqs, runs: Path, errors: Path) -> None:
    """Run one model on the given (size, condition, base group) jobs and append the results."""
    print(f"\nloading {model_name} (downloads the weights the first time) ...", flush=True)
    model = load_model(model_name, args.device)
    waiting: dict = {}
    done, failed_in_a_row, start = 0, 0, time.perf_counter()

    def note(job, text: str) -> None:
        with errors.open("a") as f:
            f.write(f"{model_name} {job}\n{text}\n")
        print(f"  problem with {model_name} {job}: {text.strip().splitlines()[-1]}", flush=True)

    def collect(block: bool) -> None:
        nonlocal done
        if not waiting:
            return
        ready, _ = wait(waiting, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in ready:
            job, meta = waiting.pop(future)
            try:
                row = {**meta, **future.result()}
            except Exception:
                note(job, traceback.format_exc())
                continue
            new = not runs.exists()
            with runs.open("a", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            done += 1
            left = (time.perf_counter() - start) / done * (len(jobs) - done) / 60
            print(f"[{model_name} {done}/{len(jobs)}, about {left:.0f} min left] {row['size']:>2} images, "
                  f"{row['condition']}, {row['base_group']}: AUC@30 {row['auc30']:.2f}", flush=True)

    with ProcessPoolExecutor(WORKERS, get_context("spawn"), start_worker) as pool:
        for size, condition, base in jobs:
            job = (size, condition, base.info["base_group"])
            try:
                spec, shared = build_group(base, condition, size, wp2, seqs)
                group = load_group(spec, seqs)
                t0 = time.perf_counter()
                pred = model.predict(group)
                seconds = time.perf_counter() - t0
                if not np.isfinite(pred.w2c).all():
                    raise ValueError("the prediction contains invalid numbers")
            except Exception:
                note(job, traceback.format_exc())
                failed_in_a_row += 1
                free_memory()
                if failed_in_a_row == 3:
                    print(f"  three problems in a row, skipping the rest of this {model_name} stage", flush=True)
                    break
                continue
            failed_in_a_row = 0
            meta = {"model": model_name, "size": size, "condition": condition, "base_group": job[2],
                    "sequence": base.sequence, "gpu_seconds": round(seconds, 2)}
            waiting[pool.submit(score_run, pred, group, shared)] = (job, meta)
            free_memory()
            collect(block=len(waiting) >= MAX_WAITING)
        while waiting:
            collect(block=True)
    del model
    free_memory()


# -- summary -----------------------------------------------------------------------------------


def main_run_auc(model: str) -> pd.Series:
    """AUC@30 per group from the main run (RTX 4090)."""
    run = {"vggt": "results/wp3/vggt", "pi3": "results/pi3/pi3"}[model]
    return pd.concat([pd.read_csv(f"{run}_{s}/groups.csv").set_index("group_id").auc30 for s in ("distractor", "blur")])


def summarise(runs: Path) -> None:
    from va4mr.detection import auroc, orient

    df = read_runs(runs)
    if df.empty:
        print("no results yet")
        return
    df["fail"] = df.auc30 < FAIL_AUC
    rows = []
    for (model, condition, size), d in df.groupby(["model", "condition", "size"]):
        distractor = d.distractor_lowest_support.dropna().astype(str).eq("True")
        rows.append({"model": model, "condition": condition, "size": size, "groups": len(d), "failures": int(d.fail.sum()),
                     "auc30_median": d.auc30.median(), "rre_mean_median": d.rre_mean.median(),
                     "rte_median": d.rte_median.median(), "abs_rel_median": d.abs_rel_group.median(),
                     "auc30_all_median": d.auc30_all.median(), "epi_inlier_median": d.epi_inlier_1px.median(),
                     "pconf_median": d.pconf_median.median(),
                     "distractor_found": f"{int(distractor.sum())}/{len(distractor)}" if len(distractor) else ""})
    table = pd.DataFrame(rows)
    table.to_csv(runs.with_name("summary.csv"), index=False, float_format="%.4f")
    suffix = {"clean": "distr_clean", "unrelated_first": "distr_unrelated_first", "blur_30": "blur_all_30",
              "unrelated_middle": "distr_unrelated_middle", "same_room_first": "distr_hard_first"}
    for model, d in table.groupby("model", sort=False):
        d = d.assign(failed=d.failures.astype(str) + "/" + d.groups.astype(str), auc=d.auc30_median.map("{:.2f}".format))
        order = [c for c in CONDITIONS if c in set(d.condition)]
        print(f"\n{model}: failed groups by number of images (errors on the same 4 images)")
        print(d.pivot(index="condition", columns="size", values="failed").loc[order].fillna("").to_string())
        print(f"\n{model}: median AUC@30")
        print(d.pivot(index="condition", columns="size", values="auc").loc[order].fillna("").to_string())
        r = df[df.model == model]
        parts = []
        for size, g in r.groupby("size"):
            if 0 < g.fail.sum() < len(g):
                y = g.fail.to_numpy()
                parts.append(f"{size} images {auroc(y, orient(g.epi_inlier_1px.to_numpy(), 1)):.2f} / {auroc(y, orient(g.in_matches_min.to_numpy(), 1)):.2f}")
        if parts:
            print(f"\n{model}: AUROC of the epipolar check / images only:  " + ",  ".join(parts))
        eight = r[r["size"] == 8]
        if len(eight):
            gpu = main_run_auc(model).reindex(eight.base_group + "__" + eight.condition.map(suffix)).to_numpy()
            new = eight.auc30_all.to_numpy()
            print(f"{model}: 8 images against the main run (RTX 4090): same label {int(((gpu < FAIL_AUC) == (new < FAIL_AUC)).sum())}"
                  f" of {len(new)}, largest AUC@30 difference {np.abs(gpu - new).max():.3f}")
    print(f"\n{len(df)} runs in {runs}")


# -- main --------------------------------------------------------------------------------------


def main(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    runs, errors = args.out / "runs.csv", args.out / "errors.txt"
    if args.summary:
        summarise(runs)
        return
    import torch

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {args.device}")
    specs = [s for f in ("wp2_distractor", "wp2_blur") for s in read_manifest(f"results/manifests/{f}.jsonl")]
    wp2 = {s.group_id: s for s in specs}
    bases = [s for s in specs if s.group_id.endswith("__distr_clean")]
    seqs = SequenceCache(args.data_root)
    missing = set()
    for name in sorted({s.sequence for s in bases} | {s.perturbation["sequence"] for s in specs
                                                      if s.scenario == "distractor" and s.perturbation}):
        try:
            seqs[name]
        except FileNotFoundError:
            missing.add(name)
    if missing:
        print(f"not in {args.data_root}, skipped: {', '.join(sorted(missing))}")

    def jobs_for(sizes: list[int]) -> list:
        jobs = []
        for size in sizes:
            for base in bases:
                for condition in CONDITIONS:
                    distractor = wp2.get(f"{base.info['base_group']}__distr_{'hard' if 'same_room' in condition else 'unrelated'}_first")
                    if condition == "same_room_first" and distractor is None:
                        continue
                    if base.sequence in missing or ("_first" in condition or "_middle" in condition) and distractor.perturbation["sequence"] in missing:
                        continue
                    jobs.append((size, condition, base))
        return jobs

    stages = STAGES
    if args.check:
        stages = [("vggt", [32]), ("pi3", [32])]
    if not (PI3_CODE / "pi3").is_dir():
        print(f"π³ is skipped: its code is not in {PI3_CODE}")
        stages = [s for s in stages if s[0] != "pi3"]
    broken = set()
    for model, sizes in stages:
        if model in broken:
            continue
        have = set(map(tuple, read_runs(runs)[KEY].astype(str).to_numpy()))
        jobs = [j for j in jobs_for(sizes) if (model, str(j[0]), j[1], j[2].info["base_group"]) not in have]
        if args.check:
            jobs = [j for j in jobs if j[1] == "unrelated_first"][:1]
        if not jobs:
            print(f"{model}, {sizes} images: nothing left to do")
            continue
        print(f"\n{model}, {sizes} images: {len(jobs)} runs")
        try:
            run_stage(model, jobs, args, wp2, seqs, runs, errors)
        except Exception:  # e.g. the weights cannot be loaded: go on with the other model
            broken.add(model)
            errors.open("a").write(f"{model}\n{traceback.format_exc()}\n")
            print(f"  {model} cannot be run: {traceback.format_exc().strip().splitlines()[-1]}  (see {errors})", flush=True)
    summarise(runs)
    if args.check:
        d = read_runs(runs)
        ok = [m for m in ("vggt", "pi3") if len(d[(d.model == m) & (d["size"] == 32)])]
        print(f"\ncheck passed for: {', '.join(ok) or 'nothing'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="one large group per model, to see that everything works")
    ap.add_argument("--summary", action="store_true", help="only print the tables of the runs in --out")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/group_size"))
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the first one available)")
    arguments = ap.parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # π³ needs an SVD that MPS does not have
    try:
        main(arguments)
    except KeyboardInterrupt:
        print("\nstopped. Everything finished so far is saved; run the same command to continue.")
