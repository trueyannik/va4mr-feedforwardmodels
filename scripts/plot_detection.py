"""WP4 figures from ``evaluate_detection.py`` output (held-out sequences).

- ``risk_coverage.{pdf,png}``: failure rate among the accepted groups vs. the fraction
  accepted, for all failures and for hidden failures, with the ideal and random rankings.
- ``auroc_scenarios.{pdf,png}``: AUROC with 95% cluster-bootstrap intervals per scenario.

Series: the dev-selected combination, the dev-selected epipolar and confidence
scores, and the dev-selected input-only baseline (from ``detection.json``). Colors are
the first four slots of a colour-blind-checked categorical palette, in fixed order,
with a distinct marker per series as a second cue. The numbers behind every point are
in ``detection_groups.csv`` / ``risk_coverage.csv``.

Example:
    python scripts/plot_detection.py --wp4 results/wp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow (fixed order)
MARKERS = ["o", "s", "^", "D"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
NAMES = {
    "combo_dev": "Combination (rank average)",
    "combo_rank": "Combination (pre-specified)",
    "epi_inlier_1px": "Epipolar inliers (1 px)",
    "epi_inlier": "Epipolar inliers (3 px)",
    "pconf_median": "Point confidence (median)",
    "pconf_mean": "Point confidence (mean)",
    "dconf_mean": "Depth confidence (mean)",
    "dconf_median": "Depth confidence (median)",
    "dp_err_median": "Depth vs. point map",
    "in_matches_min": "Image only: fewest matches",
    "in_matches_mean": "Image only: mean matches",
    "in_sharpness_min": "Image only: sharpness",
}
POOLS = ["pooled", "clean", "overlap", "isolated", "blur", "distractor"]
POOL_NAMES = {"pooled": "All scenarios", "clean": "Clean", "overlap": "Low overlap", "isolated": "Isolated view",
              "blur": "Motion blur", "distractor": "Distractor"}


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.6)


def risk_coverage_figure(curves: pd.DataFrame, groups: pd.DataFrame, series: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True)
    h = groups[(groups.split == "held-out") & (groups.pool == "pooled")]
    for ax, label, title in zip(axes, ["fail", "hidden"], ["All failures", "Hidden failures"]):
        c = curves[curves.label == label]
        hl = h[h.label == label]
        n, n_pos = int(hl.n.iloc[0]), int(hl.n_pos.iloc[0])
        for name, ls in [("random", ":"), ("ideal", "-")]:
            d = c[c.score == name]
            ax.plot(d.coverage, d.risk, color=INK2, linewidth=1.0, linestyle=ls, zorder=2)
        rnd = c[c.score == "random"].risk.iloc[0]
        ax.annotate("random", (0.02, rnd), xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
        ideal = c[c.score == "ideal"]
        knee = ideal[ideal.risk > 0].coverage.min()
        ax.annotate("ideal", (knee, 0), xytext=(-24, 4), textcoords="offset points", fontsize=7, color=INK2)
        for k, s in enumerate(series):
            d = c[c.score == s]
            # markers at a few coverages (staggered per series) as a second cue besides colour
            marks = [int(len(d) * f) for f in (0.55 + 0.03 * k, 0.75 + 0.03 * k)]
            ax.plot(d.coverage, d.risk, color=SLOTS[k], linewidth=1.6, zorder=3 + k, label=NAMES.get(s, s),
                    marker=MARKERS[k], markevery=marks, markersize=5, markeredgecolor="white", markeredgewidth=0.8)
        style(ax)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, None)
        ax.set_xlabel("Coverage (fraction of groups accepted)", fontsize=8, color=INK)
        ax.set_ylabel("Failure rate among accepted", fontsize=8, color=INK)
        ax.set_title(f"{title} (held-out, {n_pos} of {n} groups)", fontsize=9, color=INK, loc="left")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=len(series), fontsize=7, frameon=False,
               labelcolor=INK, handlelength=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"risk_coverage.{ext}", dpi=200)
    plt.close(fig)


def auroc_figure(groups: pd.DataFrame, series: list[str], out: Path) -> None:
    g = groups[(groups.split == "held-out") & (groups.label == "fail")]
    pools = [p for p in POOLS if p in set(g.pool)]
    fig, ax = plt.subplots(figsize=(5.6, 3.9), constrained_layout=True)
    offsets = [(k - (len(series) - 1) / 2) * 0.17 for k in range(len(series))]
    labels = []
    for i, pool in enumerate(pools):
        gp = g[g.pool == pool].set_index("score")
        n, n_pos = int(gp.n.iloc[0]), int(gp.n_pos.iloc[0])
        labels.append(f"{POOL_NAMES.get(pool, pool)}\n{n_pos} of {n} fail")
        for k, s in enumerate(series):
            if s not in gp.index:
                continue
            r = gp.loc[s]
            y = i + offsets[k]
            ax.plot([r.auroc_lo, r.auroc_hi], [y, y], color=SLOTS[k], linewidth=1.2, zorder=3)
            ax.plot([r.auroc], [y], marker=MARKERS[k], color=SLOTS[k], markersize=6, markeredgecolor="white",
                    markeredgewidth=0.9, linestyle="none", zorder=4, label=NAMES.get(s, s) if i == 0 else None)
    ax.axvline(0.5, color=INK2, linewidth=0.8, linestyle=":", zorder=1)
    ax.annotate("chance", (0.5, -0.5), xytext=(3, 0), textcoords="offset points", fontsize=7, color=INK2,
                va="center")
    style(ax)
    ax.grid(False, axis="y")
    ax.set_yticks(range(len(pools)), labels, fontsize=7.5)
    ax.set_ylim(len(pools) - 0.4, -0.6)
    shown = g[g.score.isin(series) & g.pool.isin(pools)]
    lo = min(0.3, np.floor(np.nanmin(shown[["auroc", "auroc_lo"]].to_numpy()) * 10) / 10)  # nothing cut off
    ax.set_xlim(lo, 1.03)
    ax.set_xticks(np.round(np.arange(lo, 1.0001, 0.1), 1))
    ax.spines["bottom"].set_bounds(lo, 1.0)
    ax.set_xlabel("AUROC for failures (held-out sequences, 95% interval)", fontsize=8, color=INK)
    fig.legend(loc="outside upper center", ncol=2, fontsize=7, frameon=False, labelcolor=INK, handlelength=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"auroc_scenarios.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wp4", default="results/wp4", help="output folder of evaluate_detection.py")
    args = ap.parse_args()
    wp4 = Path(args.wp4)
    selected = json.loads((wp4 / "detection.json").read_text())["dev_selected"]
    series = ["combo_dev", selected["epipolar"], selected["confidence"], selected["input-only"]]
    groups = pd.read_csv(wp4 / "detection_groups.csv")
    curves = pd.read_csv(wp4 / "risk_coverage.csv")
    risk_coverage_figure(curves, groups, series, wp4)
    auroc_figure(groups, series, wp4)
    print(f"wrote {wp4}/risk_coverage.{{pdf,png}}, {wp4}/auroc_scenarios.{{pdf,png}} (series: {', '.join(series)})")


if __name__ == "__main__":
    main()
