#!/usr/bin/env python3
"""Drop groups whose added same-scene image overlaps the group after all.

The rule of ``make_scenarios.py distractor`` (< 5% overlap) only sees pixels with a measured
depth. ETH3D depth has large holes, so an overlap can be missed. Here every hole is filled
with the nearest measured depth and the overlap is computed again, in both directions, with
the same function. A group is dropped if any image of it reaches ``--max-filled``.
``--drop-sequences`` drops the same-scene image for whole sequences.

    python scripts/check_added_images.py --data-root data/eth3d_slam \
        --manifests hall.jsonl sfm.jsonl --max-filled 0.1 --drop-sequences sfm_bench \
        --out distractor.jsonl --table added_image_check.csv
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from va4mr.data.groups import SequenceCache
from va4mr.geometry import covisibility, invert_se3

MIN_DEPTH = 1e-6


def fill_holes(depth: np.ndarray) -> np.ndarray:
    """Give every pixel without a depth the value of the nearest pixel that has one."""
    hole = ~(np.isfinite(depth) & (depth > MIN_DEPTH))
    if not hole.any() or hole.all():
        return depth
    idx = distance_transform_edt(hole, return_distances=False, return_indices=True)
    return depth[tuple(idx)]


def max_overlap(seq, group_idx: list[int], added: int, fill: bool) -> float:
    prep = fill_holes if fill else (lambda d: d)
    w2c = invert_se3(seq.c2w)
    d_add, best = prep(seq.load_depth(added)), 0.0
    for i in group_idx:
        d = prep(seq.load_depth(i))
        a = covisibility(d, seq.K, seq.c2w[i], d_add, seq.K, w2c[added], stride=4)["consistent"]
        b = covisibility(d_add, seq.K, seq.c2w[added], d, seq.K, w2c[i], stride=4)["consistent"]
        best = max(best, float(np.nan_to_num(a)), float(np.nan_to_num(b)))
    return best


def check(g: dict, data_root: Path) -> dict:
    seq = SequenceCache(data_root)[g["sequence"]]
    idx, added = [seq.index_of(t) for t in g["timestamps"]], seq.index_of(g["perturbation"]["timestamp"])
    return {
        "base_group": g["info"]["base_group"],
        "sequence": g["sequence"],
        "added_timestamp": g["perturbation"]["timestamp"],
        "valid_depth": float((seq.load_depth(added) > MIN_DEPTH).mean()),
        "overlap_measured": max_overlap(seq, idx, added, fill=False),
        "overlap_filled": max_overlap(seq, idx, added, fill=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--manifests", type=Path, nargs="+", required=True)
    ap.add_argument("--max-filled", type=float, default=0.1)
    ap.add_argument("--drop-sequences", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    args = ap.parse_args()

    lines = [ln for m in args.manifests for ln in m.read_text().splitlines() if ln.strip()]
    groups = [json.loads(ln) for ln in lines]
    same_scene = [bool(g["perturbation"]) and g["perturbation"].get("kind") == "hard" for g in groups]
    first = {g["info"]["base_group"]: g for g, s in zip(groups, same_scene) if s}
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(partial(check, data_root=args.data_root), first.values()))
    for r in rows:
        r["dropped"] = r["overlap_filled"] >= args.max_filled or r["sequence"] in args.drop_sequences
    dropped = {r["base_group"] for r in rows if r["dropped"]}
    keep = [ln for ln, g, s in zip(lines, groups, same_scene) if not (s and g["info"]["base_group"] in dropped)]

    args.out.write_text("\n".join(keep) + "\n")
    with args.table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"same-scene images: {len(rows)} base groups checked, dropped for {len(dropped)}: {sorted(dropped)}")
    print(f"wrote {len(keep)} of {len(lines)} groups to {args.out}")


if __name__ == "__main__":
    main()
