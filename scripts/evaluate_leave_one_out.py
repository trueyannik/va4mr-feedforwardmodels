"""Which per-image score finds a distractor in first position, and what does removing it fix? (CPU)

``run_leave_one_out.py`` stored the result of every single removal for the groups with
a distractor in first position. This script applies each per-image score as a removal
rule: the image the score rates worst is dropped, and the stored re-run without that
image is looked up. No GPU needed.

Per rule and distractor kind (``unrelated``, ``hard`` = same room):

- ``*_hit``: how often the dropped image is the distractor;
- ``*_fail``: groups whose remaining true images still fail (AUC@30 < 0.7) after the re-run.

A tie for the worst image counts in proportion (two tied images: half each), so the
values are expectations and can be fractions.

Rules: the per-image scores of the main run (``scores_views.csv``), the focal length
(distance from the group's median, as in ``va4mr.scores.focal`` on the branch with the
additional experiments), the order-stability score per image (from ``poses.npz``), the
rank average of the five dev-selected scores of the report, the rank average of the
epipolar check and the focal length, a random image and the distractor itself.

Writes ``results/removal/first_position_all_rules.csv``.

    python scripts/evaluate_leave_one_out.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from va4mr.scores.order_stability import order_disagreement

# label -> (column of scores_views.csv, +1 if higher means more reliable)
SCORES = {
    "Epipolar check": ("epi_inlier", +1),
    "Epipolar, median distance": ("epi_sampson", -1),
    "Two-view reference (8-point), rotation": ("ref_rot_err", -1),
    "Two-view reference (8-point), translation": ("ref_trans_err", -1),
    "Two-view reference (5-point), rotation": ("ref5_rot_err", -1),
    "Two-view reference (5-point), translation": ("ref5_trans_err", -1),
    "Depth against point map, error": ("dp_err_median", -1),
    "Depth against point map, agreement": ("dp_agree", +1),
    "Confidence, points (median)": ("pconf_median", +1),
    "Confidence, points (mean)": ("pconf_mean", +1),
    "Confidence, depth (median)": ("dconf_median", +1),
    "Confidence, depth (mean)": ("dconf_mean", +1),
    "Multi-view agreement": ("mv_agree", +1),
    "No other image confirms it (support)": ("mv_support", +1),
    "Fewest matches (images only)": ("in_matches", +1),
    "Sharpness (images only)": ("in_sharpness", +1),
}
# per-image forms of the five scores selected on the development sequences (report, Table 4)
FIVE = ["Epipolar check", "Two-view reference (5-point), translation", "Depth against point map, error",
        "Confidence, points (median)", "No other image confirms it (support)"]


def finite(r: np.ndarray) -> np.ndarray:
    """Reliability with NaN as the least reliable value."""
    return np.where(np.isfinite(r), r, -np.inf)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/wp3/vggt_distractor", help="main run of the distractor scenario")
    ap.add_argument("--poses", default="results/stability/vggt_distractor/poses.npz")
    ap.add_argument("--loo", default="results/removal/vggt_distractor_first_loo/leave_one_out.csv")
    ap.add_argument("--out", default="results/removal/first_position_all_rules.csv")
    args = ap.parse_args()
    runs = Path(args.runs)

    sv = pd.read_csv(runs / "scores_views.csv")
    sv = sv.merge(pd.read_csv(runs / "views.csv")[["group_id", "view", "is_distractor"]], on=["group_id", "view"])
    sv = sv.merge(pd.read_csv(runs / "groups.csv")[["group_id", "info_distractor_kind", "info_distractor_pos"]], on="group_id")
    sv = sv[sv.info_distractor_pos == "first"]
    loo = pd.read_csv(args.loo)
    fails = {(g, v): a < 0.7 for g, v, a in zip(loo.group_id, loo.removed_view, loo.auc30_after)}
    with np.load(args.poses) as z:
        poses = {str(g): {k: z[k][i, : int(z["n_views"][i])] for k in
                          ("w2c_fwd", "w2c_rev", "K_fwd", "depth_median_fwd", "depth_median_rev")}
                 for i, g in enumerate(z["group_ids"])}

    def reliabilities(gid: str, d: pd.DataFrame) -> dict[str, np.ndarray]:
        rel = {name: finite(sign * d[col].to_numpy(float)) for name, (col, sign) in SCORES.items()}
        p = poses[gid]
        f = (p["K_fwd"][:, 0, 0] + p["K_fwd"][:, 1, 1]) / 2
        rel["Focal length"] = -np.abs(f - np.median(f))
        stab = order_disagreement(p["w2c_fwd"], p["w2c_rev"], p["depth_median_fwd"], p["depth_median_rev"])[1]["stab_pose"]
        rel["Reverse pass (per image)"] = finite(-stab)
        rel["Combination of the five (per image)"] = np.mean([rankdata(rel[n]) for n in FIVE], axis=0)
        rel["Worst of the two (epipolar + focal)"] = (rankdata(rel["Epipolar check"]) + rankdata(rel["Focal length"])) / 2
        return rel

    totals: dict[str, dict[str, float]] = {}
    counts = {}
    for kind, x in sv.groupby("info_distractor_kind"):
        counts[kind] = x.group_id.nunique()
        for gid, d in x.groupby("group_id"):
            d = d.sort_values("view")
            is_d = d.is_distractor.to_numpy(bool)
            picks = {name: np.flatnonzero(r == r.min()) for name, r in reliabilities(gid, d).items()}
            picks["Random image"] = np.arange(len(d))
            picks["Best possible (the distractor)"] = np.flatnonzero(is_d)
            for name, low in picks.items():
                t = totals.setdefault(name, {})
                t[f"{kind}_hit"] = t.get(f"{kind}_hit", 0.0) + is_d[low].mean()
                t[f"{kind}_fail"] = t.get(f"{kind}_fail", 0.0) + np.mean([fails[(gid, int(v))] for v in low])
    rows = []
    for name, t in totals.items():
        row = {"rule": name}
        for kind, n in counts.items():
            row[f"{kind}_hit"] = t[f"{kind}_hit"] / n
            row[f"{kind}_fail"] = t[f"{kind}_fail"]
        rows.append(row)
    cols = ["rule", "unrelated_hit", "unrelated_fail", "hard_hit", "hard_fail"]
    table = pd.DataFrame(rows)[cols].sort_values(["unrelated_fail", "hard_fail"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(f"groups: {counts}")
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
