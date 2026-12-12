"""Compare models on the same groups, above all: does the distractor position matter?

VGGT treats the first image as its reference frame; π³ has no reference frame. This
script puts both side by side on the same manifests:

1. Errors per scenario level: failure rate (AUC@30 < 0.7), hidden failures, median AUC@30
   and rotation error.
2. Distractor position: for every base group and distractor kind, the failure in first
   vs. middle position (paired counts: first only, middle only, both).
3. Distractor view: is the model *most confident* about the distractor (the
   "confidently wrong" case; VGGT's depth and point heads separately, π³ has one head),
   and is it the view with the least multi-view support?
4. Detection (with ``--wp4``): held-out AUROC of the reported scores per scenario.

Arguments are ``name=prefix`` with run folders ``<prefix>_<scenario>/``, e.g.:

    python scripts/compare_models.py vggt=results/wp3/vggt pi3=results/pi3/pi3 \\
        --wp4 vggt=results/wp4 pi3=results/pi3/wp4 --out results/pi3/compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ["clean", "overlap", "isolated", "blur", "distractor"]
LEVELS = {"clean": [], "overlap": ["info_overlap_bin"], "isolated": [], "blur": ["info_blur_mode", "info_blur_px"],
          "distractor": ["info_distractor_kind", "info_distractor_pos"]}
FAIL_AUC = 0.7
HIDDEN_ABSREL = 0.065


def parse_pairs(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        name, _, path = it.partition("=")
        if not path:
            raise SystemExit(f"expected name=path, got {it!r}")
        out[name] = path
    return out


def load_groups(prefix: str) -> pd.DataFrame:
    frames = []
    for sc in SCENARIOS:
        f = Path(f"{prefix}_{sc}") / "groups.csv"
        if f.exists():
            g = pd.read_csv(f)
            g["scenario_run"] = sc
            frames.append(g)
    if not frames:
        raise SystemExit(f"no runs found for {prefix}_<scenario>")
    df = pd.concat(frames, ignore_index=True)
    df["fail"] = df.auc30 < FAIL_AUC
    df["hidden"] = df.fail & (df.abs_rel_group <= HIDDEN_ABSREL)
    return df


def errors_by_level(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in models.items():
        for sc, by in LEVELS.items():
            d = df[df.scenario_run == sc]
            if d.empty:
                continue
            by = [b for b in by if b in d.columns]
            for key, x in (d.groupby(by, dropna=False) if by else [((), d)]):
                key = key if isinstance(key, tuple) else (key,)
                rows.append({"model": name, "scenario": sc, "level": " / ".join(str(k) for k in key) or "all",
                             "n": len(x), "fail_rate": x.fail.mean(), "hidden_rate": x.hidden.mean(),
                             "auc30_median": x.auc30.median(), "rre_median": x.rre_mean.median()})
    return pd.DataFrame(rows)


def position_effect(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in models.items():
        d = df[(df.scenario_run == "distractor") & (df.info_distractor_kind != "none")]
        for kind, x in d.groupby("info_distractor_kind"):
            p = x.pivot_table(index="info_base_group", columns="info_distractor_pos", values="fail", aggfunc="first")
            p = p.dropna()
            if not {"first", "middle"} <= set(p.columns):
                continue
            first, middle = p["first"].astype(bool), p["middle"].astype(bool)
            rows.append({"model": name, "kind": kind, "n_bases": len(p), "fail_first": first.mean(),
                         "fail_middle": middle.mean(), "both": int((first & middle).sum()),
                         "first_only": int((first & ~middle).sum()), "middle_only": int((~first & middle).sum())})
    return pd.DataFrame(rows)


def distractor_views(prefixes: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, prefix in prefixes.items():
        d = Path(f"{prefix}_distractor")
        if not (d / "scores_views.csv").exists():
            continue
        v = pd.read_csv(d / "views.csv")[["group_id", "view", "is_distractor"]]
        s = pd.read_csv(d / "scores_views.csv")[["group_id", "view", "dconf_mean", "pconf_mean", "mv_support"]]
        g = pd.read_csv(d / "groups.csv")[["group_id", "info_distractor_kind", "info_distractor_pos"]]
        m = v.merge(s, on=["group_id", "view"]).merge(g, on="group_id")
        m = m[m.info_distractor_kind != "none"]
        per_group = []
        for gid, x in m.groupby("group_id"):
            dis = x[x.is_distractor.astype(bool)]
            if len(dis) != 1:
                continue
            others = x[~x.is_distractor.astype(bool)]
            row = {"kind": x.info_distractor_kind.iloc[0], "position": x.info_distractor_pos.iloc[0],
                   "least_support": bool(dis.mv_support.iloc[0] <= x.mv_support.min())}
            for head, col in [("depth", "dconf_mean"), ("point", "pconf_mean")]:
                c = dis[col].iloc[0]
                # fraction of the other views the distractor is more confident than (1 = most confident)
                row[f"{head}_conf_pct"] = float((others[col] < c).mean())
                row[f"{head}_most_conf"] = bool(c >= x[col].max())
            per_group.append(row)
        pg = pd.DataFrame(per_group)
        for (kind, pos), x in pg.groupby(["kind", "position"]):
            rows.append({"model": name, "kind": kind, "position": pos, "n_groups": len(x),
                         "depth_conf_pct": x.depth_conf_pct.median(), "depth_most_conf": x.depth_most_conf.mean(),
                         "point_conf_pct": x.point_conf_pct.median(), "point_most_conf": x.point_most_conf.mean(),
                         "least_support": x.least_support.mean()})
    return pd.DataFrame(rows)


def detection(wp4: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, folder in wp4.items():
        f = Path(folder) / "detection_groups.csv"
        if not f.exists():
            continue
        g = pd.read_csv(f)
        sel = json.loads((Path(folder) / "detection.json").read_text()).get("dev_selected", {})
        keep = ["combo_dev", *sel.values()]
        g = g[(g.split == "held-out") & (g.label == "fail") & g.score.isin(keep)]
        for _, r in g.iterrows():
            rows.append({"model": name, "pool": r.pool, "score": r.score, "n_pos": r.n_pos, "auroc": r.auroc,
                         "auroc_lo": r.auroc_lo, "auroc_hi": r.auroc_hi})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=prefix, run folders are <prefix>_<scenario>/")
    ap.add_argument("--wp4", nargs="*", default=[], help="name=folder of evaluate_detection.py output")
    ap.add_argument("--out", default=None, help="write the tables as CSV here")
    args = ap.parse_args()
    prefixes = parse_pairs(args.runs)
    models = {name: load_groups(prefix) for name, prefix in prefixes.items()}
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)

    tables = {
        "errors_by_level": errors_by_level(models),
        "distractor_position": position_effect(models),
        "distractor_views": distractor_views(prefixes),
        "detection": detection(parse_pairs(args.wp4)),
    }
    e = tables["errors_by_level"]
    print("failure rate (AUC@30 < 0.7) and median AUC@30 per scenario level:")
    wide = e.pivot_table(index=["scenario", "level"], columns="model", values=["n", "fail_rate", "auc30_median"],
                         sort=False)
    print(wide.round(3).to_string())
    if not tables["distractor_position"].empty:
        print("\ndistractor position (paired by base group):")
        print(tables["distractor_position"].round(3).to_string(index=False))
    if not tables["distractor_views"].empty:
        print("\ndistractor view: median confidence percentile among the group's views (1 = more confident than "
              "all others), fraction where it is the most confident view (depth / point head), and fraction "
              "where it has the least multi-view support:")
        print(tables["distractor_views"].round(3).to_string(index=False))
    if not tables["detection"].empty:
        print("\nheld-out detection AUROC (label fail):")
        print(tables["detection"].pivot_table(index=["score"], columns=["pool", "model"], values="auroc")
              .round(2).to_string())
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, t in tables.items():
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\nwrote {out}/{{{','.join(tables)}}}.csv")


if __name__ == "__main__":
    main()
