"""How should the epipolar distances of all matches be summarised in one score?

The epipolar check counts the share of matches within 1 px of the predicted epipolar geometry
(Sampson distance). This script compares it with other limits, the median, the mean and
the root mean square of the same distances. It also measures the distances with the true
cameras, which shows how many matches are wrong to begin with.

Matching is that of ``va4mr.scores.image_scores``: SIFT, mutual nearest neighbours, ratio
test, pairs with at least 15 matches.

    python scripts/compare_epipolar_summaries.py

Reads ``results/cameras/vggt.npz`` and the TUM images (about 5 minutes on 4 cores, no GPU).
The distances are kept in ``outputs/epipolar_distances``, so a second call is fast. Writes to
``results/epipolar_summaries``:
    auroc.csv         AUROC of every summary on the development and the held-out sequences
    true_cameras.csv  clean groups: share of matches close to and far from the true geometry
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_detection import load

from va4mr.cameras import load_cameras
from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.detection import auroc, cluster_bootstrap
from va4mr.image_ops import vggt_crop_transform
from va4mr.scores.image_scores import fundamental_from_pose, match_features, sampson_distance, sift_features, to_gray

MIN_MATCHES = 15
USED = "share below 1 px"
SUMMARIES = {  # functions of the distances in px, higher = more reliable
    "share below 0.5 px": lambda d: np.mean(d < 0.5),
    USED: lambda d: np.mean(d < 1),
    "share below 2 px": lambda d: np.mean(d < 2),
    "share below 3 px": lambda d: np.mean(d < 3),
    "share below 10 px": lambda d: np.mean(d < 10),
    "median": lambda d: -np.median(d),
    "mean": lambda d: -np.mean(d),
    "root mean square": lambda d: -np.sqrt(np.mean(d**2)),
    "mean, capped at 3 px": lambda d: -np.mean(np.minimum(d, 3)),
}


def group_distances(spec, w2c: np.ndarray, K: np.ndarray, seqs: SequenceCache) -> dict[str, np.ndarray]:
    """Distances of all matches of a group with the predicted and with the true cameras."""
    group = load_group(spec, seqs)
    h, w = group.images[0].shape[:2]
    tf = vggt_crop_transform(w, h)
    K_true = tf.apply_intrinsics(group.K)
    features = [sift_features(to_gray(tf.apply_image(image))) for image in group.images]
    pred, true = [], []
    for i in range(len(K)):
        for j in range(i + 1, len(K)):
            a, b = match_features(features[i], features[j])
            if len(a) < MIN_MATCHES:
                continue
            x, y = features[i].kp[a], features[j].kp[b]
            pred.append(sampson_distance(fundamental_from_pose(K[i], K[j], w2c[j] @ np.linalg.inv(w2c[i])), x, y))
            if group.eval_mask[i] and group.eval_mask[j]:  # a distractor has no true pose
                relative = np.linalg.inv(group.c2w[j]) @ group.c2w[i]
                true.append(sampson_distance(fundamental_from_pose(K_true[i], K_true[j], relative), x, y))
    return {k: np.concatenate(v).astype(np.float32) if v else np.zeros(0, np.float32) for k, v in (("pred", pred), ("true", true))}


def work(jobs: list, data_root: str, cache: Path) -> int:
    import cv2

    cv2.setNumThreads(1)
    seqs = SequenceCache(data_root)
    for spec, w2c, K in jobs:
        np.savez_compressed(cache / f"{spec.group_id}.npz", **group_distances(spec, w2c, K, seqs))
    return len(jobs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--cache", type=Path, default=Path("outputs/epipolar_distances"))
    ap.add_argument("--out", type=Path, default=Path("results/epipolar_summaries"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    groups = load(Path("results/wp3"), "vggt")
    groups = groups[~groups.is_control].reset_index(drop=True)
    specs = {s.group_id: s for f in sorted(Path("results/manifests").glob("*.jsonl")) for s in read_manifest(f)}
    cameras = load_cameras("results/cameras/vggt.npz")
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(specs[g], *cameras[g]) for g in groups.group_id if not (args.cache / f"{g}.npz").exists()]
    print(f"{len(groups)} groups, distances missing for {len(jobs)}", flush=True)
    chunks = [jobs[k : k + 10] for k in range(0, len(jobs), 10)]
    with ProcessPoolExecutor(args.workers) as pool:
        done = 0
        for n in pool.map(work, chunks, [args.data_root] * len(chunks), [args.cache] * len(chunks)):
            done += n
            print(f"  {done}/{len(jobs)}", flush=True)
    distances = {}
    for g in groups.group_id:
        with np.load(args.cache / f"{g}.npz") as z:
            distances[g] = {"pred": z["pred"], "true": z["true"]}

    # a group without enough matches counts as least reliable, as in WP4
    values = {n: np.array([f(d) if len(d := distances[g]["pred"]) else -1e9 for g in groups.group_id]) for n, f in SUMMARIES.items()}
    rows = []
    for split in ("dev", "held-out"):
        m = (groups.split == split).to_numpy()
        y, c = groups.fail.to_numpy()[m], groups.cluster.to_numpy()[m]
        used = values[USED][m]
        for name, v in values.items():
            r = v[m]
            lo, hi = cluster_bootstrap(lambda i: auroc(y[i], r[i]) - auroc(y[i], used[i]), c, args.n_boot)
            rows.append({"split": split, "summary": name, "groups": len(y), "failures": int(y.sum()), "auroc": auroc(y, r),
                         "minus_1px": auroc(y, r) - auroc(y, used), "minus_1px_lo": lo, "minus_1px_hi": hi})
    table = pd.DataFrame(rows)

    rows = []
    for sequence, d in groups[groups.scenario_run == "clean"].groupby("sequence"):
        t = [distances[g]["true"] for g in d.group_id if len(distances[g]["true"])]
        rows.append({"sequence": sequence, "groups": len(t), **{f"share_{name}": float(np.median([np.mean(f(x)) for x in t]))
                     for name, f in (("below_1px", lambda x: x < 1), ("above_10px", lambda x: x > 10))}})
    true = pd.DataFrame(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "auroc.csv", index=False, float_format="%.4f")
    true.to_csv(args.out / "true_cameras.csv", index=False, float_format="%.4f")
    print("\nAUROC (VGGT)")
    print(table.pivot(index="summary", columns="split", values="auroc").loc[list(SUMMARIES)].round(3).to_string())
    print("\nclean groups with the true cameras: median share of the matches")
    print(true.round(3).to_string(index=False))
    print(f"\nwrote auroc.csv and true_cameras.csv to {args.out}/")


if __name__ == "__main__":
    main()
