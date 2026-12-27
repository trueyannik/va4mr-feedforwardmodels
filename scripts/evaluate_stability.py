"""Order stability as a failure detector: evaluation of ``run_order_stability.py`` (CPU).

Joins the stability scores (``<--stability>/<model>_<scenario>/stability_groups.csv``)
with the errors and WP3 scores of the main run (``<--runs>/<model>_<scenario>/``) and
evaluates them with the WP4 protocol of ``evaluate_detection.py``: failure labels from
the main run, the variant selected on the development sequences, numbers on the
held-out sequences, 95% cluster-bootstrap intervals over base groups.

Prints and writes to ``--out`` (default: the stability folder):

- the reproduction check: the given-order pass against the main run's errors;
- ``detection_stability.csv``: AUROC of every ``stab_*`` variant and of the reference
  scores (epipolar check, images-only baseline, combination of the five, combination
  plus stability) per split, pool and label, with paired differences;
- ``order_effect.csv``: failures of the given-order and the reversed pass per scenario
  level (a distractor in first position is last in the reversed pass);
- ``stability.json``: selection, definitions, code version.

Example:
    python scripts/evaluate_stability.py --n-boot 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_detection as ed  # noqa: E402  (same loader, labels, splits and pools as WP4)

from va4mr.detection import auroc, cluster_bootstrap, orient, rank_average, risk_coverage  # noqa: E402
from va4mr.provenance import git_state  # noqa: E402
from va4mr.scores import GROUP_DIRECTIONS  # noqa: E402
from va4mr.scores.order_stability import STAB_DIRECTIONS  # noqa: E402


def load(runs: Path, stability: Path, model: str) -> pd.DataFrame:
    """Main-run table (errors, WP3 scores, labels) with the stability columns joined per scenario."""
    df = ed.load(runs, model)
    frames = []
    for sc, d in df.groupby("scenario_run", sort=False):
        path = stability / f"{model}_{sc}" / "stability_groups.csv"
        if not path.exists():
            print(f"skipping {sc}: no {path}")
            continue
        s = pd.read_csv(path)
        keep = ["group_id", *[c for c in s.columns if c.startswith("stab_") or c.endswith(("_fwd", "_rev"))]]
        m = d.merge(s[keep], on="group_id", how="left", validate="one_to_one")
        missing = int(m["stab_pose_median"].isna().sum()) if "stab_pose_median" in m else len(m)
        if missing:
            print(f"warning: {sc}: {missing} of {len(m)} groups have no stability score")
        frames.append(m)
    if not frames:
        raise SystemExit(f"no stability results under {stability}")
    return pd.concat(frames, ignore_index=True)


def reproduction(df: pd.DataFrame) -> pd.DataFrame:
    """The given-order pass must reproduce the main run (same GPU type: identical; otherwise close)."""
    rows = []
    for sc, d in df.groupby("scenario_run", sort=False):
        d = d[d.auc30_fwd.notna()]
        diff = (d.auc30_fwd - d.auc30).abs()
        flips = ((d.auc30_fwd < ed.FAIL_AUC) != d.fail).sum()
        rows.append({"scenario": sc, "groups": len(d), "max_abs_diff_auc30": diff.max(),
                     "groups_diff_above_0.01": int((diff > 0.01).sum()), "label_flips": int(flips),
                     "max_abs_diff_rre_median": (d.rre_median_fwd - d.rre_median).abs().max()})
    return pd.DataFrame(rows)


def pools_of(df: pd.DataFrame, split: str) -> dict[str, pd.DataFrame]:
    in_split = df if split == "all" else df[df.split == split]
    pools = {"pooled": in_split[~in_split.is_control]}
    pools.update({sc: in_split[in_split.scenario_run == sc] for sc in ed.SCENARIOS})
    return {k: v for k, v in pools.items() if not v.empty}


def interval(fn, clusters: np.ndarray, n_boot: int) -> tuple[float, float]:
    return cluster_bootstrap(fn, clusters, n_boot) if n_boot > 0 else (np.nan, np.nan)


def detection_table(df: pd.DataFrame, selected_stab: str, wp4_selected: dict[str, str], n_boot: int) -> pd.DataFrame:
    five = {wp4_selected[f]: GROUP_DIRECTIONS[wp4_selected[f]] for f in ed.MODEL_FAMILIES if f in wp4_selected}
    six = {**five, selected_stab: STAB_DIRECTIONS[selected_stab]}
    epi, base = wp4_selected.get("epipolar"), wp4_selected.get("input-only")
    rows = []
    for split in ["held-out", "dev"]:
        for pool, d in pools_of(df, split).items():
            combo5, combo6 = rank_average(d, five), rank_average(d, six)
            for label in ["fail", "hidden"]:
                keep = np.ones(len(d), bool) if label == "fail" else (~d.fail | d.hidden).to_numpy()
                dl = d[keep]
                y = dl[label].to_numpy()
                if y.sum() == 0 or y.all():
                    continue
                cl = dl.cluster.to_numpy()
                rel = {c: orient(dl[c].to_numpy(), s) for c, s in STAB_DIRECTIONS.items() if c in dl}
                for name, col in [("epipolar", epi), ("images_only", base)]:
                    if col:
                        rel[name] = orient(dl[col].to_numpy(), GROUP_DIRECTIONS[col])
                rel["combination_of_five"] = combo5[keep]
                rel["combination_plus_stability"] = combo6[keep]
                main = {selected_stab, "epipolar", "images_only", "combination_of_five", "combination_plus_stability"}
                for score, r in rel.items():
                    row = {"split": split, "pool": pool, "label": label, "score": score,
                           "selected": score == selected_stab, "n": len(y), "n_pos": int(y.sum()),
                           "auroc": auroc(y, r), "auroc_lo": np.nan, "auroc_hi": np.nan}
                    if score in main:
                        row["auroc_lo"], row["auroc_hi"] = interval(lambda i, r=r: auroc(y[i], r[i]), cl, n_boot)
                    for ref in ("images_only", "epipolar", "combination_of_five"):
                        row[f"d_vs_{ref}"] = row[f"d_vs_{ref}_lo"] = row[f"d_vs_{ref}_hi"] = np.nan
                        if ref in rel and score in main and score != ref:
                            b = rel[ref]
                            row[f"d_vs_{ref}"] = row["auroc"] - auroc(y, b)
                            row[f"d_vs_{ref}_lo"], row[f"d_vs_{ref}_hi"] = interval(
                                lambda i, r=r, b=b: auroc(y[i], r[i]) - auroc(y[i], b[i]), cl, n_boot)
                    if split == "held-out" and pool == "pooled" and score in main:
                        cov, risk = risk_coverage(y, r)
                        row["risk_at_80"] = float(risk[np.searchsorted(cov, 0.8)])
                    rows.append(row)
    return pd.DataFrame(rows)


def order_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Failures of the two passes per scenario level, on all sequences (ground truth, not a score)."""
    d = df[df.auc30_rev.notna()].copy()
    d["fail_fwd"] = d.auc30_fwd < ed.FAIL_AUC
    d["fail_rev"] = d.auc30_rev < ed.FAIL_AUC

    def col(name: str) -> pd.Series:
        return d[name].astype(object) if name in d else pd.Series("", index=d.index, dtype=object)

    blur = col("info_blur_mode").fillna("") + " " + col("info_blur_px").map(lambda v: "" if pd.isna(v) else f"{v:g}px")
    distr = col("info_distractor_kind").fillna("") + " " + col("info_distractor_pos").fillna("")
    d["level"] = np.where(d.scenario_run == "blur", blur, np.where(d.scenario_run == "distractor", distr, ""))
    d["level"] = d["level"].astype(str).str.strip()
    g = d.groupby(["scenario_run", "level"], sort=False)
    out = g.agg(groups=("fail_fwd", "size"), fail_fwd=("fail_fwd", "sum"), fail_rev=("fail_rev", "sum"),
                auc30_fwd=("auc30_fwd", "median"), auc30_rev=("auc30_rev", "median"),
                stab_pose_median=("stab_pose_median", "median")).reset_index()
    out["fail_only_fwd"] = g.apply(lambda x: int((x.fail_fwd & ~x.fail_rev).sum()), include_groups=False).to_numpy()
    out["fail_only_rev"] = g.apply(lambda x: int((~x.fail_fwd & x.fail_rev).sum()), include_groups=False).to_numpy()
    out["fail_both"] = g.apply(lambda x: int((x.fail_fwd & x.fail_rev).sum()), include_groups=False).to_numpy()
    return out


def fmt(a: float, lo: float, hi: float) -> str:
    if not np.isfinite(a):
        return "-"
    return f"{a:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else f"{a:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/wp3", help="main run: <model>_<scenario>/ with errors and WP3 scores")
    ap.add_argument("--stability", default="results/stability", help="output folders of run_order_stability.py")
    ap.add_argument("--model", default="vggt")
    ap.add_argument("--wp4", default="results/wp4/detection.json", help="dev selection of the main evaluation")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    stability = Path(args.stability)
    out = Path(args.out or stability)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)

    df = load(Path(args.runs), stability, args.model)
    wp4_selected = json.loads(Path(args.wp4).read_text())["dev_selected"]

    rep = reproduction(df)
    print("\nreproduction of the main run by the given-order pass:")
    print(rep.round(4).to_string(index=False))

    dev = df[(df.split == "dev") & ~df.is_control]
    dev_auroc = {c: auroc(dev.fail.to_numpy(), orient(dev[c].to_numpy(), s)) for c, s in STAB_DIRECTIONS.items()}
    selected = max(dev_auroc, key=lambda c: (dev_auroc[c] if np.isfinite(dev_auroc[c]) else -1.0))
    print(f"\ndev selection ({len(dev)} groups, {int(dev.fail.sum())} failures):")
    for c, a in sorted(dev_auroc.items(), key=lambda kv: -kv[1]):
        print(f"  {c:24s} {a:.3f}{'  <- selected' if c == selected else ''}")

    table = detection_table(df, selected, wp4_selected, args.n_boot)
    effect = order_effect(df)
    table.to_csv(out / "detection_stability.csv", index=False, float_format="%.4f")
    effect.to_csv(out / "order_effect.csv", index=False, float_format="%.4f")
    meta = {
        "runs": args.runs, "stability": str(stability), "model": args.model, "args": vars(args), "repo": git_state(),
        "selected": selected, "dev_auroc": dev_auroc, "wp4_selected": wp4_selected,
        "definitions": {"fail": f"auc30 < {ed.FAIL_AUC} in the main run", "dev": ed.DEV, "nan": "least reliable",
                        "combination_plus_stability": "rank average of the five dev-selected scores and the "
                                                      "selected stability score"},
        "reproduction": rep.to_dict("records"),
    }
    (out / "stability.json").write_text(json.dumps(meta, indent=2, default=str))

    h = table[table.split == "held-out"]
    names = [selected, "epipolar", "images_only", "combination_of_five", "combination_plus_stability"]
    print("\nheld-out, all scenarios (row for Table 2):")
    for label in ["fail", "hidden"]:
        t = h[(h.pool == "pooled") & (h.label == label) & h.score.isin(names)].set_index("score").reindex(names)
        if t.n.notna().any():
            print(f"\n  label {label}: {int(t.n.dropna().iloc[0])} groups, {int(t.n_pos.dropna().iloc[0])} positives")
        for s, r in t.iterrows():
            extra = "" if s != selected else (
                f"   vs images only {r.d_vs_images_only:+.3f} [{r.d_vs_images_only_lo:+.3f}, {r.d_vs_images_only_hi:+.3f}]"
                f"   vs epipolar {r.d_vs_epipolar:+.3f} [{r.d_vs_epipolar_lo:+.3f}, {r.d_vs_epipolar_hi:+.3f}]")
            risk = f"   failures at 80% coverage {100 * r.risk_at_80:.1f}%" if label == "fail" else ""
            print(f"  {s:28s} {fmt(r.auroc, r.auroc_lo, r.auroc_hi)}{risk}{extra}")
    print("\nheld-out, per scenario, label fail (row for Table 5):")
    per = h[(h.label == "fail") & h.score.isin(names)]
    cells = per.assign(cell=[fmt(a, lo, hi) for a, lo, hi in zip(per.auroc, per.auroc_lo, per.auroc_hi)])
    print(cells.pivot(index="score", columns="pool", values="cell").reindex(index=names, columns=["pooled", *ed.SCENARIOS])
          .fillna("-").to_string())
    counts = per.drop_duplicates("pool").set_index("pool")[["n_pos", "n"]].T
    print(counts.reindex(columns=[c for c in ["pooled", *ed.SCENARIOS] if c in counts.columns]).to_string())
    print("\nall stability variants, held-out pooled (label fail):")
    v = h[(h.pool == "pooled") & (h.label == "fail") & h.score.str.startswith("stab_")]
    print(v[["score", "auroc"]].sort_values("auroc", ascending=False).round(3).to_string(index=False))
    print("\ngiven order vs. reversed order (all sequences, ground truth):")
    print(effect.round(3).to_string(index=False))
    print(f"\nwrote {out}/detection_stability.csv, order_effect.csv, stability.json")


if __name__ == "__main__":
    main()
