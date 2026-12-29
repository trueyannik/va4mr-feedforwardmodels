"""Compare repeated results with the committed ones, number by number.

For every table (.csv) and array file (.npz) below ``--new``, the file with the same
relative path is looked up in the reference folders (first match wins). Rows are matched
by ``group_id`` (plus ``view``) where present, otherwise by position. Reported per file: the
number of values that are not exactly equal, the largest absolute difference, and the
column where it occurs. For manifests (.jsonl): the number of groups that differ, and in
which fields (``info.*`` only describes a group and does not change its images).

    python scripts/check_reproduction.py --new /workspace/repro/results --reference results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SKIP_COLUMNS = {"score_s", "runtime_fwd_s", "runtime_rev_s"}  # run times differ between machines


def compare_arrays(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """Number of unequal entries and the largest absolute difference (NaN equals NaN)."""
    if a.shape != b.shape:
        return max(a.size, b.size), float("inf")
    if a.dtype.kind in "fiub" and b.dtype.kind in "fiub":
        a, b = a.astype(float), b.astype(float)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        if same.all():
            return 0, 0.0
        d = np.abs(a - b)[~same]
        return int((~same).sum()), float("inf") if np.isnan(d).any() else float(d.max())
    unequal = int((a.astype(str) != b.astype(str)).sum())
    return unequal, float("inf") if unequal else 0.0


def compare_csv(new: Path, ref: Path) -> tuple[int, int, float, str]:
    a, b = pd.read_csv(new, low_memory=False), pd.read_csv(ref, low_memory=False)
    keys = [k for k in ("group_id", "view") if k in a.columns and k in b.columns]
    if keys and not a.duplicated(keys).any():
        a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    missing = set(b.columns) ^ set(a.columns)
    if missing or len(a) != len(b):
        return b.size, b.size, float("inf"), f"rows {len(a)}/{len(b)}, columns {sorted(missing)[:4]}"
    total = unequal = 0
    worst, where = 0.0, ""
    for c in b.columns:
        if c in SKIP_COLUMNS:
            continue
        n, d = compare_arrays(a[c].to_numpy(), b[c].to_numpy())
        total, unequal = total + len(b), unequal + n
        if d > worst:
            worst, where = d, c
    return total, unequal, worst, where


def of_groups(z: dict, keep: set[str]) -> dict:
    """The camera file ``z`` (one row per group or per view) without groups outside ``keep``."""
    g = np.array([str(x) in keep for x in z["group_id"]])
    v = np.repeat(g, z["n_views"])
    return {k: a[g if k in ("group_id", "n_views") else v] for k, a in z.items()}


def compare_npz(new: Path, ref: Path) -> tuple[int, int, float, str]:
    total = unequal = 0
    worst, where = 0.0, ""
    with np.load(new, allow_pickle=False) as fa, np.load(ref, allow_pickle=False) as fb:
        a, b = dict(fa), dict(fb)
        if set(a) != set(b):
            return 1, 1, float("inf"), "different arrays"
        if {"group_id", "n_views"} <= set(b) and len(a["group_id"]) > len(b["group_id"]):
            # the committed camera files leave out the unchanged copies of clean groups
            extra = len(a["group_id"]) - len(b["group_id"])
            a = of_groups(a, set(b["group_id"].astype(str)))
            print(f"          {new.name}: {extra} groups are not in the reference and are left out")
        for k in b:
            n, d = compare_arrays(a[k], b[k])
            total, unequal = total + b[k].size, unequal + n
            if d > worst:
                worst, where = d, k
    return total, unequal, worst, where


def compare_manifest(new: Path, ref: Path) -> tuple[int, int, float, str]:
    a, b = ([json.loads(line) for line in p.read_text().splitlines() if line.strip()] for p in (new, ref))
    if [x["group_id"] for x in a] != [x["group_id"] for x in b]:
        return len(b), len(b), float("inf"), "the list of groups"
    fields, unequal = set(), 0
    for x, y in zip(a, b):
        d = {k for k in x.keys() | y.keys() if k != "info" and x.get(k) != y.get(k)}
        i, j = x.get("info", {}), y.get("info", {})
        d |= {f"info.{k}" for k in i.keys() | j.keys() if i.get(k) != j.get(k)}
        fields, unequal = fields | d, unequal + bool(d)
    return len(b), unequal, 0.0 if not unequal else float("nan"), ", ".join(sorted(fields))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--reference", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    exact = different = unmatched = 0
    for f in sorted(p for p in args.new.rglob("*") if p.suffix in (".csv", ".npz", ".jsonl")):
        rel = f.relative_to(args.new)
        ref = next((r / rel for r in args.reference if (r / rel).exists()), None)
        if ref is None:
            unmatched += "parts" not in rel.parts
            if "parts" not in rel.parts:
                print(f"NO REFERENCE  {rel}")
            continue
        if f.suffix == ".jsonl":
            total, unequal, worst, where = compare_manifest(f, ref)
        else:
            total, unequal, worst, where = (compare_csv if f.suffix == ".csv" else compare_npz)(f, ref)
        exact, different = exact + (unequal == 0), different + (unequal > 0)
        print(f"{'EXACT    ' if unequal == 0 else 'DIFFERENT'} {str(rel):48s} {unequal}/{total} unequal"
              + (f", max |diff| {worst:.3g} in {where}" if unequal else ""))
    print(f"\n{exact} files exact, {different} different, {unmatched} without a reference")


if __name__ == "__main__":
    main()
