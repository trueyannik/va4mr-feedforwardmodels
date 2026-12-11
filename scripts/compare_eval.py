"""Compare evaluation runs side by side, one table per metric (rows: sequences, columns: runs).

Example:
    python scripts/compare_eval.py results/wp1_baseline/vggt_undistorted results/wp1_baseline/vggt_raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = [
    "rre_mean", "rte_mean", "auc30", "ate_rmse",
    "abs_rel", "abs_rel_group", "scale_spread", "pt_err_median", "pt_err_rel", "focal_err",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="evaluation folders containing summary.csv")
    ap.add_argument("--stat", default="median", choices=["mean", "median"])
    args = ap.parse_args()

    tables = {Path(r).name: pd.read_csv(Path(r) / "summary.csv", header=[0, 1], index_col=0) for r in args.runs}
    first = next(iter(tables.values()))
    n = first.iloc[:, 0].astype(int).rename("n_groups")
    print(f"groups per sequence: {n.to_dict()}")
    for metric in METRICS:
        cols = {name: t[(metric, args.stat)] for name, t in tables.items() if (metric, args.stat) in t.columns}
        if cols:
            print(f"\n{metric} ({args.stat} over groups)")
            print(pd.DataFrame(cols).round(4).to_string())


if __name__ == "__main__":
    main()
