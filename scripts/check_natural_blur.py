"""Do the main results depend on natural motion blur in the original TUM images?

The TUM sequences are filmed by hand, so the "clean" images can already be blurred, and the
WP2 blur lengths are blur *added* to the originals. This script checks whether the
natural blur drives the findings.

1. Blur estimate per image. Every 16th pixel is back-projected with the true depth, moved
   into the camera as it was shortly before and after the image (true poses), and projected
   again. The distance travelled, scaled to the exposure time, is the length of the blur
   streak. The value of the image is the median over its pixels.
   TUM does not publish the exposure time. The default, 1/30 s, is the time between two
   frames, so the estimate is an UPPER LIMIT. The ranking of the images does not depend on it.
2. Blur estimate per group: the mean over its images, without an inserted distractor.
3. Main results again without the groups above the given percentiles of the clean groups.

Limit of the check: fast camera motion also means less overlap. Removing fast groups removes
low-overlap groups as well, and the two effects cannot be separated here.

    python scripts/check_natural_blur.py

Needs the TUM sequences and the result tables of WP3 and WP4, no GPU. Writes to
``results/natural_blur``: ``images.csv`` (blur per image), ``groups.csv`` (blur per group)
and ``summary.csv`` (main results per subset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_detection import MODEL_FAMILIES, load

from va4mr.data.groups import read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT, TumSequence, interpolate_poses, read_groundtruth
from va4mr.detection import auroc, cluster_bootstrap, orient, rank_average
from va4mr.geometry import invert_se3, project_points, transform_points
from va4mr.scores import GROUP_DIRECTIONS

FRAME_TIME = 1 / 30  # s, time between two TUM frames: the longest possible exposure
HALF_WINDOW = 0.05  # s, the camera motion is measured from 50 ms before to 50 ms after the image
PIXEL_STEP = 16  # use every 16th pixel in both directions
MODELS = {"vggt": ("results/wp3", "results/wp4"), "pi3": ("results/pi3", "results/pi3/wp4")}


# -- 1. blur per image ---------------------------------------------------------------------


def blur_length(depth: np.ndarray, K: np.ndarray, c2w_before: np.ndarray, c2w_image: np.ndarray,
                c2w_after: np.ndarray, exposure: float) -> float:
    """Median length (pixels) of the blur streaks in one image, for the given exposure time."""
    v, u = np.nonzero(depth > 0)
    keep = (v % PIXEL_STEP == PIXEL_STEP // 2) & (u % PIXEL_STEP == PIXEL_STEP // 2)
    u, v = u[keep], v[keep]
    z = depth[v, u]
    points = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    world = transform_points(c2w_image, points)
    pixels = []
    for c2w in (c2w_before, c2w_after):
        uv, z_new = project_points(transform_points(invert_se3(c2w), world), K)
        pixels.append(np.where(z_new[:, None] > 0, uv, np.nan))
    distance = np.linalg.norm(pixels[1] - pixels[0], axis=1)
    return float(np.nanmedian(distance)) * exposure / (2 * HALF_WINDOW)


def image_table(timestamps: dict[str, set[float]], data_root: Path, exposure: float) -> pd.DataFrame:
    """Blur estimate for every image that is used in a manifest."""
    rows = []
    for name, stamps in sorted(timestamps.items()):
        try:
            seq = TumSequence(name, data_root=data_root)
        except FileNotFoundError:
            print(f"  {name}: not found in {data_root}, skipped")
            continue
        t = np.array(sorted(stamps))
        gt = read_groundtruth(seq.root / "groundtruth.txt")
        before, ok_before = interpolate_poses(*gt, t - HALF_WINDOW)
        after, ok_after = interpolate_poses(*gt, t + HALF_WINDOW)
        for k, stamp in enumerate(t):
            px = np.nan  # no true pose around this image
            if ok_before[k] and ok_after[k]:
                i = seq.index_of(stamp)
                px = blur_length(seq.load_depth(i), seq.K, before[k], seq.frames[i].c2w, after[k], exposure)
            rows.append({"sequence": name, "timestamp": f"{stamp:.6f}", "blur_px": px})
    return pd.DataFrame(rows)


# -- 2. blur per group ---------------------------------------------------------------------


def group_table(specs: list, images: pd.DataFrame) -> pd.DataFrame:
    """Mean blur estimate over the images of every group (the distractor is not among them)."""
    blur = dict(zip(zip(images.sequence, images.timestamp), images.blur_px))
    rows = []
    for s in specs:
        px = pd.Series([blur.get((s.sequence, f"{t:.6f}"), np.nan) for t in s.timestamps], dtype=float)
        rows.append({"group_id": s.group_id, "blur_px": px.mean()})  # NaN values are ignored
    return pd.DataFrame(rows).drop_duplicates("group_id")


# -- 3. main results per subset --------------------------------------------------------------


def failure_counts(df: pd.DataFrame) -> dict[str, str]:
    """Failures / groups for the scenarios that carry the findings."""
    blur = df[df.scenario_run == "blur"]
    dist = df[df.scenario_run == "distractor"]
    subsets = {"clean": df[df.scenario_run == "clean"], "blur control": blur[blur.info_blur_mode == "none"]}
    for px in (5, 15, 30, 50):
        subsets[f"added blur {px} px"] = blur[(blur.info_blur_mode == "all") & (blur.info_blur_px == px)]
    for kind in ("unrelated", "hard"):
        for pos in ("first", "middle"):
            sel = (dist.info_distractor_kind == kind) & (dist.info_distractor_pos == pos)
            subsets[f"{kind} distractor, {pos}"] = dist[sel]
    return {name: f"{int(d.fail.sum())}/{len(d)}" for name, d in subsets.items()}


def detection(df: pd.DataFrame, selected: dict[str, str], n_boot: int) -> dict[str, str]:
    """Held-out AUROC of the combined score, the epipolar check and the image-only baseline."""
    h = df[(df.split == "held-out") & ~df.is_control]
    y = h.fail.to_numpy()
    combo = {selected[f]: GROUP_DIRECTIONS[selected[f]] for f in MODEL_FAMILIES if f in selected}
    ours = rank_average(h, combo)
    epipolar = orient(h[selected["epipolar"]].to_numpy(), GROUP_DIRECTIONS[selected["epipolar"]])
    baseline = orient(h[selected["input-only"]].to_numpy(), GROUP_DIRECTIONS[selected["input-only"]])

    def gain(i: np.ndarray) -> float:
        return auroc(y[i], ours[i]) - auroc(y[i], baseline[i])

    lo, hi = cluster_bootstrap(gain, h.cluster.to_numpy(), n_boot)
    return {
        "held-out failures": f"{int(y.sum())}/{len(y)}",
        "AUROC combined": f"{auroc(y, ours):.3f}",
        "AUROC epipolar": f"{auroc(y, epipolar):.3f}",
        "AUROC image only": f"{auroc(y, baseline):.3f}",
        "combined minus image only": f"{gain(np.arange(len(y))):+.3f} [{lo:+.3f}, {hi:+.3f}]",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/natural_blur"))
    ap.add_argument("--exposure", type=float, default=FRAME_TIME, help="exposure time in s (default: 1/30, the maximum)")
    ap.add_argument("--keep", type=float, nargs="+", default=[75, 50],
                    help="keep the groups up to these percentiles of the clean groups' blur estimate")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    specs = [s for f in sorted(Path("results/manifests").glob("*.jsonl")) for s in read_manifest(f)]
    timestamps: dict[str, set[float]] = {}
    for s in specs:
        timestamps.setdefault(s.sequence, set()).update(s.timestamps)

    print("1. blur estimate per image (upper limit)" if args.exposure == FRAME_TIME else "1. blur estimate per image")
    images = image_table(timestamps, args.data_root, args.exposure)
    images.to_csv(args.out / "images.csv", index=False, float_format="%.3f")
    print(images.groupby("sequence").blur_px.describe(percentiles=[0.5, 0.9]).round(1).to_string())
    print(f"  images without a true pose around them: {int(images.blur_px.isna().sum())}")

    groups = group_table(specs, images)
    groups.to_csv(args.out / "groups.csv", index=False, float_format="%.3f")

    columns = {}
    for model, (runs, wp4) in MODELS.items():
        df = load(Path(runs), model).merge(groups, on="group_id", validate="one_to_one")
        df = df[df.blur_px.notna()]  # drops the sequences that are not on disk
        selected = json.loads((Path(wp4) / "detection.json").read_text())["dev_selected"]
        clean = df[df.scenario_run == "clean"]
        if model == "vggt":
            rho = clean.blur_px.corr(clean.info_overlap_min, method="spearman")
            print(f"\n2. clean groups: Spearman correlation of blur estimate and overlap (worst pair): {rho:.2f}")
        subsets = {"all groups": df}
        for p in args.keep:
            cut = np.percentile(clean.blur_px, p)
            subsets[f"slowest {p:g}% (<= {cut:.1f} px)"] = df[df.blur_px <= cut]
        for name, d in subsets.items():
            columns[(model, name)] = {**failure_counts(d), **detection(d, selected, args.n_boot)}

    summary = pd.DataFrame(columns)
    summary.to_csv(args.out / "summary.csv")
    print("\n3. main results (failures / groups; AUROC on the held-out sequences)")
    for model in MODELS:
        print(f"\n{model}\n{summary[model].to_string()}")
    print(f"\nwrote images.csv, groups.csv and summary.csv to {args.out}/")


if __name__ == "__main__":
    main()
