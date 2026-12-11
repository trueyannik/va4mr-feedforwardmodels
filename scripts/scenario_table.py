"""Errors per scenario level (e.g. overlap bin, blur length, distractor kind and position).

The grouping columns are chosen from the run's scenario unless ``--by`` is given. If
the run folder also has ``scores_groups.csv`` (``compute_scores.py``), a second table
shows the reliability scores per level.

Examples:
    python scripts/scenario_table.py results/wp2/vggt_overlap
    python scripts/scenario_table.py results/wp2/vggt_blur --split sequence
    python scripts/scenario_table.py results/wp2/vggt_distractor --by info_distractor_kind info_distractor_pos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_BY = {
    "clean": ["sequence"],
    "overlap": ["info_overlap_bin"],
    "isolated": ["sequence"],
    "blur": ["info_blur_mode", "info_blur_px"],
    "distractor": ["info_distractor_kind", "info_distractor_pos"],
}
METRICS = ["auc30", "rre_mean", "rte_mean", "abs_rel_group", "scale_spread", "pt_err_rel", "focal_err"]
SCORES = ["dconf_mean", "pconf_mean", "dp_agree", "mv_agree", "mv_support_min", "epi_inlier", "epi_sampson",
          "ref_rot_err", "ref5_rot_err", "in_matches_min", "in_sharpness_min"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="evaluation folders containing groups.csv")
    ap.add_argument("--by", nargs="+", default=None, help="grouping columns of groups.csv")
    ap.add_argument("--split", nargs="*", default=[], help="extra grouping columns, e.g. sequence")
    ap.add_argument("--stat", default="median", choices=["mean", "median"])
    args = ap.parse_args()

    for run in args.runs:
        groups = pd.read_csv(Path(run) / "groups.csv")
        scenarios = groups["scenario"].unique().tolist()
        if args.by:
            by = args.by
        elif len(scenarios) == 1:
            by = DEFAULT_BY.get(scenarios[0], ["sequence"])
        else:
            by = ["scenario"]
        by = [*args.split, *[c for c in by if c not in args.split]]
        cols = [c for c in METRICS if c in groups]
        g = groups.groupby(by, dropna=False)
        table = g[cols].agg(args.stat)
        table.insert(0, "n", g.size())
        table["auc30<0.7"] = g["auc30"].apply(lambda x: (x < 0.7).mean())
        print(f"\n{run}: {args.stat} per {', '.join(by)} ({len(groups)} groups)")
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(table.round(3).to_string())
        scores_path = Path(run) / "scores_groups.csv"
        if scores_path.exists():
            scores = pd.read_csv(scores_path)
            keep = ["group_id", *[c for c in SCORES if c in scores]]
            merged = groups[["group_id", *by]].merge(scores[keep], on="group_id")
            st = merged.groupby(by, dropna=False)[keep[1:]].agg(args.stat)
            print(f"  scores ({args.stat}; see va4mr.scores.GROUP_DIRECTIONS for which way is better):")
            with pd.option_context("display.width", 200, "display.max_rows", 500):
                print(st.round(3).to_string())


if __name__ == "__main__":
    main()
