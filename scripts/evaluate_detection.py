"""WP4: how well the WP3 reliability scores detect VGGT failures.

Reads ``groups.csv`` (errors) and ``scores_groups.csv`` (scores) of every scenario run
``<--runs>/<--model>_<scenario>/`` (default ``results/wp3/vggt_*``) and writes to ``--out``
(default ``results/wp4``):

- ``detection_groups.csv``: per split, pool, label and score: AUROC (with a 95%
  cluster-bootstrap interval), AUPRC, AURC, E-AURC, Spearman rho with AUC@30.
- ``detection_views.csv``: per-view distractor detection (AUROC, top-1 accuracy).
- ``risk_coverage.csv``: curves for the figure (``plot_detection.py``).
- ``detection.json``: definitions, arguments and code version.

Definitions:
- failure: AUC@30 < 0.7; hidden failure: a failure with group AbsRel <= 6.5% (the
  clean 90th percentile). The ``hidden`` label compares hidden failures with
  successes and leaves the visible failures out.
- splits: dev = fr1_xyz, fr1_desk (scores and thresholds were designed there);
  held-out = the other four sequences (the numbers to report); all.
- pools: each scenario with its clean controls, and ``pooled`` = all scenarios with
  the blur/distractor controls removed (they repeat the clean groups).
- dev selection: per family, the score with the best AUROC on the dev pool (label
  fail). Report these on held-out; picking the best of ~30 scores on held-out
  itself would overstate the result.
- combo_rank: mean percentile rank of one pre-specified score per family (fixed
  before looking at any WP4 result). combo_dev: the same over the dev-selected
  model scores. lr_dev: logistic regression on all scores, fit on dev only
  (calibration, reported on held-out only).

Example:
    python scripts/evaluate_detection.py --n-boot 1000
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from va4mr.detection import auroc, cluster_bootstrap, detection_row, orient, rank_average, risk_coverage, top1_accuracy
from va4mr.provenance import git_state
from va4mr.scores import GROUP_DIRECTIONS, INPUT_ONLY, VIEW_DIRECTIONS

SCENARIOS = ["clean", "overlap", "isolated", "blur", "distractor"]
DEV = ["fr1_xyz", "fr1_desk"]
FAIL_AUC = 0.7
HIDDEN_ABSREL = 0.065
# one score per family, fixed before any WP4 result
COMBO = {"dconf_mean": +1, "dp_agree": +1, "mv_agree": +1, "epi_inlier": +1, "ref_rot_err": -1}
VIEW_COMBO = {"dconf_mean": +1, "dp_agree": +1, "mv_agree": +1, "epi_inlier": +1, "ref_rot_err": -1}
MODEL_FAMILIES = ["confidence", "depth-point", "multi-view", "epipolar", "two-view ref."]


def family(score: str) -> str:
    if score in INPUT_ONLY:
        return "input-only"
    for prefix, name in [("dconf", "confidence"), ("pconf", "confidence"), ("dp_", "depth-point"),
                         ("mv_", "multi-view"), ("epi_", "epipolar"), ("ref", "two-view ref."),
                         ("combo", "combination"), ("lr_", "calibration")]:
        if score.startswith(prefix):
            return name
    return "other"


def load(runs: Path, model: str = "vggt") -> pd.DataFrame:
    frames = []
    for sc in SCENARIOS:
        d = runs / f"{model}_{sc}"
        if not (d / "scores_groups.csv").exists():
            print(f"skipping {sc}: no scores in {d}")
            continue
        g = pd.read_csv(d / "groups.csv")
        s = pd.read_csv(d / "scores_groups.csv")
        s = s.drop(columns=[c for c in s.columns if c != "group_id" and c in g.columns])
        m = g.merge(s, on="group_id", validate="one_to_one")
        m["scenario_run"] = sc
        frames.append(m)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = np.where(df.sequence.isin(DEV), "dev", "held-out")
    df["fail"] = df.auc30 < FAIL_AUC
    df["hidden"] = df.fail & (df.abs_rel_group <= HIDDEN_ABSREL)
    base = df["info_base_group"] if "info_base_group" in df else pd.Series(np.nan, index=df.index)
    df["cluster"] = base.fillna(df.group_id)
    blur_ctrl = df.get("info_blur_mode", pd.Series(index=df.index, dtype=object)).eq("none")
    distr_ctrl = df.get("info_distractor_kind", pd.Series(index=df.index, dtype=object)).eq("none")
    df["is_control"] = (df.scenario_run.isin(["blur", "distractor"])) & (blur_ctrl | distr_ctrl)
    return df


def fit_lr(df: pd.DataFrame, scores: list[str]) -> np.ndarray:
    """Failure probability from a logistic regression on dev (deduplicated pool).

    The regularisation strength C comes from cross-validated AUROC on dev. The folds keep
    each base group together and spread the failures over the folds: a fold without
    failures has no AUROC, which would make the average undefined for every C.
    """
    X = np.column_stack([orient(df[c].to_numpy(), GROUP_DIRECTIONS[c]) for c in scores])
    train = (df.split == "dev").to_numpy() & ~df.is_control.to_numpy()
    y, clusters = df.fail[train].to_numpy(), df.cluster[train].to_numpy()
    scaler = StandardScaler().fit(X[train])
    n_splits = max(2, min(5, len(set(clusters[y]))))  # at most one fold per base group with a failure
    cv = list(StratifiedGroupKFold(n_splits=n_splits).split(X[train], y, clusters))
    grid = np.logspace(-4, 4, 10)  # scikit-learn's grid for Cs=10
    # l1_ratios=(0,): plain L2 penalty (explicit, as scikit-learn 1.9 asks; the default from 1.10)
    kwargs = dict(cv=cv, scoring="roc_auc", class_weight="balanced", max_iter=10000, l1_ratios=(0.0,))
    try:  # scikit-learn >= 1.10 takes the grid as alphas = 1 / C
        lr = LogisticRegressionCV(alphas=1 / grid, **kwargs)
    except TypeError:
        lr = LogisticRegressionCV(Cs=grid, **kwargs)
    with warnings.catch_warnings():  # notices about future defaults; both attribute layouts are handled below
        warnings.simplefilter("ignore", FutureWarning)
        lr.fit(scaler.transform(X[train]), y)
        C = 1 / float(np.ravel(lr.alpha_)[0]) if hasattr(lr, "alpha_") else float(np.ravel(lr.C_)[0])
    fold_fail = [int(y[te].sum()) for _, te in cv]
    print(f"lr_dev: fit on {train.sum()} dev groups ({int(y.sum())} failures, per fold {fold_fail}), C = {C:.3g}")
    return lr.predict_proba(scaler.transform(X))[:, 1]


def dev_selection(df: pd.DataFrame, scores: list[str]) -> dict[str, str]:
    """Per family, the score with the best AUROC for failures on the dev pool."""
    d = df[(df.split == "dev") & ~df.is_control]
    y = d.fail.to_numpy()
    best: dict[str, tuple[float, str]] = {}
    for c in scores:
        a = auroc(y, orient(d[c].to_numpy(), GROUP_DIRECTIONS[c]))
        f = family(c)
        if np.isfinite(a) and a > best.get(f, (-1.0, ""))[0]:
            best[f] = (a, c)
    for f, (a, c) in best.items():
        print(f"dev selection: {f:14s} {c:18s} AUROC {a:.3f}")
    return {f: c for f, (a, c) in best.items()}


def group_tables(df: pd.DataFrame, n_boot: int, selected: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = [c for c in GROUP_DIRECTIONS if c in df.columns]
    df = df.copy()
    df["lr_dev"] = -fit_lr(df, scores)  # reliability = minus failure probability
    combo_dev = {selected[f]: GROUP_DIRECTIONS[selected[f]] for f in MODEL_FAMILIES if f in selected}
    curve_scores = {"combo_rank", "combo_dev", "lr_dev", *selected.values()}
    main_scores = curve_scores
    rows, curves = [], []
    for split in ["held-out", "dev", "all"]:
        in_split = df if split == "all" else df[df.split == split]
        pools = {"pooled": in_split[~in_split.is_control]}
        pools.update({sc: in_split[in_split.scenario_run == sc] for sc in SCENARIOS})
        for pool, d in pools.items():
            if d.empty:
                continue
            combo = rank_average(d, COMBO)
            combo_d = rank_average(d, combo_dev)
            for label in ["fail", "hidden"]:
                dl = d if label == "fail" else d[~d.fail | d.hidden]
                keep = np.ones(len(d), bool) if label == "fail" else (~d.fail | d.hidden).to_numpy()
                y = dl[label].to_numpy()
                if y.sum() == 0:
                    continue
                rel_all = {c: orient(dl[c].to_numpy(), GROUP_DIRECTIONS[c]) for c in scores}
                rel_all["combo_rank"] = combo[keep]
                rel_all["combo_dev"] = combo_d[keep]
                if split == "held-out":
                    rel_all["lr_dev"] = dl["lr_dev"].to_numpy()
                base = rel_all.get(selected.get("input-only", ""))
                cl = dl.cluster.to_numpy()
                for score, rel in rel_all.items():
                    row = detection_row(y, rel, quality=dl.auc30.to_numpy(), clusters=cl, n_boot=n_boot)
                    # paired difference to the input-only baseline (same bootstrap resamples)
                    row["d_auroc_vs_input"] = row["d_lo"] = row["d_hi"] = np.nan
                    if base is not None and score in main_scores and 0 < y.sum() < len(y):
                        row["d_auroc_vs_input"] = row["auroc"] - auroc(y, base)
                        if n_boot > 0:
                            row["d_lo"], row["d_hi"] = cluster_bootstrap(
                                lambda i, r=rel: auroc(y[i], r[i]) - auroc(y[i], base[i]), cl, n_boot)
                    rows.append({"split": split, "pool": pool, "label": label, "score": score,
                                 "family": family(score), **row})
                    if split == "held-out" and pool == "pooled" and score in curve_scores:
                        cov, risk = risk_coverage(y, rel)
                        curves.append(pd.DataFrame({"label": label, "score": score, "coverage": cov, "risk": risk}))
                if split == "held-out" and pool == "pooled":
                    cov, risk = risk_coverage(y, -y.astype(float))
                    curves.append(pd.DataFrame({"label": label, "score": "ideal", "coverage": cov, "risk": risk}))
                    curves.append(pd.DataFrame({"label": label, "score": "random", "coverage": cov,
                                                "risk": np.full(len(y), y.mean())}))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def view_table(runs: Path, model: str = "vggt") -> pd.DataFrame:
    d = runs / f"{model}_distractor"
    v = pd.read_csv(d / "views.csv")[["group_id", "view", "sequence", "is_distractor"]]
    s = pd.read_csv(d / "scores_views.csv")
    g = pd.read_csv(d / "groups.csv")[["group_id", "sequence", "info_distractor_kind", "info_distractor_pos"]]
    g = g.rename(columns={"sequence": "group_sequence"})
    m = v.merge(s, on=["group_id", "view"], validate="one_to_one").merge(g, on="group_id")
    m = m[m.info_distractor_kind != "none"]
    m["split"] = np.where(m.group_sequence.isin(DEV), "dev", "held-out")
    scores = [c for c in VIEW_DIRECTIONS if c in m.columns]
    rows = []
    for split in ["held-out", "dev", "all"]:
        ms = m if split == "all" else m[m.split == split]
        subsets = {("all", "all"): ms}
        for (kind, pos), d_ in ms.groupby(["info_distractor_kind", "info_distractor_pos"]):
            subsets[(kind, pos)] = d_
        for (kind, pos), d_ in subsets.items():
            y = d_.is_distractor.to_numpy(bool)
            rel_all = {c: orient(d_[c].to_numpy(), VIEW_DIRECTIONS[c]) for c in scores}
            rel_all["combo_rank"] = rank_average(d_, VIEW_COMBO)
            for score, rel in rel_all.items():
                row = detection_row(y, rel, n_boot=0)
                rows.append({"split": split, "kind": kind, "position": pos, "score": score, "family": family(score),
                             "n_groups": d_.group_id.nunique(), "n_views": len(d_), "auroc": row["auroc"],
                             "auprc": row["auprc"], "top1": top1_accuracy(d_.group_id.to_numpy(), y, rel),
                             "top1_chance": float((1.0 / d_.groupby("group_id").size()).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/wp3", help="folder with <model>_<scenario>/ runs")
    ap.add_argument("--model", default="vggt", help="model prefix of the run folders (vggt, pi3)")
    ap.add_argument("--out", default="results/wp4")
    ap.add_argument("--selection-from", default=None,
                    help="detection.json of another run: reuse its dev selection instead of selecting anew")
    ap.add_argument("--n-boot", type=int, default=1000, help="cluster-bootstrap resamples for the AUROC interval")
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(runs, args.model)
    if args.selection_from:
        selected = json.loads(Path(args.selection_from).read_text())["dev_selected"]
        print(f"dev selection reused from {args.selection_from}: {selected}")
    else:
        selected = dev_selection(df, [c for c in GROUP_DIRECTIONS if c in df.columns])
    groups, curves = group_tables(df, args.n_boot, selected)
    groups["dev_selected"] = groups.score.isin(selected.values())
    views = view_table(runs, args.model)
    groups.to_csv(out / "detection_groups.csv", index=False, float_format="%.4f")
    views.to_csv(out / "detection_views.csv", index=False, float_format="%.4f")
    curves.to_csv(out / "risk_coverage.csv", index=False, float_format="%.4f")
    meta = {
        "runs": str(runs), "model": args.model, "args": vars(args), "repo": git_state(),
        "definitions": {"fail": f"auc30 < {FAIL_AUC}", "hidden": f"fail and abs_rel_group <= {HIDDEN_ABSREL}",
                        "dev": DEV, "combo": COMBO, "view_combo": VIEW_COMBO, "nan": "least reliable"},
        "dev_selected": selected,
        "counts": df.groupby(["split", "scenario_run"]).agg(n=("fail", "size"), fail=("fail", "sum"),
                                                            hidden=("hidden", "sum")).reset_index().to_dict("records"),
    }
    (out / "detection.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    main_scores = [*selected.values(), "combo_rank", "combo_dev", "lr_dev"]
    h = groups[(groups.split == "held-out") & (groups.pool == "pooled") & groups.score.isin(main_scores)]
    print("\nmain table: dev-selected score per family, combinations (held-out; full table in detection_groups.csv)")
    for label in ["fail", "hidden"]:
        t = h[h.label == label].sort_values("auroc", ascending=False)
        n, n_pos = int(t.n.iloc[0]), int(t.n_pos.iloc[0])
        print(f"\nheld-out, pooled, label {label} ({n} groups, {n_pos} positives):")
        print(t[["score", "family", "auroc", "auroc_lo", "auroc_hi", "d_auroc_vs_input", "d_lo", "d_hi", "auprc",
                 "e_aurc", "spearman"]]
              .round(3).to_string(index=False))
    per = groups[(groups.split == "held-out") & (groups.label == "fail") & groups.score.isin(main_scores)]
    mat = per.pivot_table(index="score", columns="pool", values="auroc")
    counts = per.drop_duplicates("pool").set_index("pool")[["n", "n_pos"]].T
    print("\nheld-out AUROC per scenario (label fail):")
    print(counts.to_string())
    print(mat.reindex(columns=["pooled", *SCENARIOS]).round(2).to_string())
    vh = views[(views.split == "held-out") & views.score.isin(
        ["combo_rank", "dconf_mean", "pconf_mean", "dp_err_median", "mv_support", "epi_inlier", "ref_rot_err",
         "in_matches", "in_sharpness"])]
    print("\nheld-out distractor-view detection (AUROC / top-1):")
    print(vh.pivot_table(index="score", columns=["kind", "position"], values=["auroc", "top1"]).round(2).to_string())
    print(f"\nwrote {out}/detection_groups.csv, detection_views.csv, risk_coverage.csv, detection.json")


if __name__ == "__main__":
    main()
