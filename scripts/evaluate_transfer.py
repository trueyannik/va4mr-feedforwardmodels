"""Failure detection on a second dataset, with every choice taken from TUM.

Nothing is selected or fitted here. The score variant of each family comes from the TUM
development sequences (``results/wp4/detection.json``, ``results/stability/stability.json``),
the failure label is the same (AUC@30 < 0.7), and the combination is the same rank average
of five scores. Prints and writes:

    auroc.csv      AUROC per score, pool and subset, with 95% bootstrap intervals over base
                   groups, and the difference to the image-only baseline
    failures.csv   failed groups per scenario level and subset

Check on TUM (must give the held-out numbers of the report):
    python scripts/evaluate_transfer.py --model vggt --runs results/wp3 --cameras cams/vggt.npz --out /tmp/tum

ETH3D:
    python scripts/evaluate_transfer.py --model vggt --runs results/eth3d --stability results/eth3d/stability \
        --cameras results/eth3d/cameras/vggt.npz --out results/eth3d/eval_vggt --subset outdoor_lab=sfm_

TUM with the scenarios that were run on ETH3D: as the first command, plus --scenarios clean blur distractor
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_detection as ed  # noqa: E402  (labels, dev/held-out split)
from evaluate_stability import load  # noqa: E402

from va4mr.cameras import cameras_of, load_cameras  # noqa: E402
from va4mr.detection import auroc, cluster_bootstrap, orient, rank_average  # noqa: E402
from va4mr.provenance import git_state  # noqa: E402
from va4mr.scores import GROUP_DIRECTIONS  # noqa: E402
from va4mr.scores.focal import focal_spread  # noqa: E402
from va4mr.scores.order_stability import STAB_DIRECTIONS  # noqa: E402

TUM_SELECTION = {
    "vggt": ("results/wp4/detection.json", "results/stability/stability.json"),
    "pi3": ("results/pi3/wp4/detection.json", "results/stability/pi3_eval/stability.json"),
}
NAMES = {"confidence": "confidence", "depth-point": "depth vs. points", "multi-view": "multi-view",
         "epipolar": "epipolar check", "two-view ref.": "two-view reference", "input-only": "images only"}


def pools_of(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """As in the report: "all" and "hidden" without the repeated controls, scenarios with them."""
    pooled = df[~df.is_control]
    pools = {"all": pooled, "hidden": pooled[~pooled.fail | pooled.hidden]}
    pools.update({sc: df[df.scenario_run == sc] for sc in ed.SCENARIOS})
    return {k: v for k, v in pools.items() if len(v)}


def level_of(df: pd.DataFrame) -> pd.Series:
    def col(name: str) -> pd.Series:
        return df[name] if name in df else pd.Series(np.nan, index=df.index)

    blur = "blur " + col("info_blur_mode").astype(str) + " " + col("info_blur_px").map(lambda v: f"{v:.1f} px")
    distr = "distractor " + col("info_distractor_kind").astype(str) + " " + col("info_distractor_pos").astype(str)
    out = df.scenario_run.astype(str).copy()
    out[df.scenario_run == "blur"] = blur[df.scenario_run == "blur"]
    out[df.scenario_run == "distractor"] = distr[df.scenario_run == "distractor"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(TUM_SELECTION))
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--stability", type=Path, default=Path("results/stability"))
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--subset", action="append", default=[], help="name=prefix of the sequence names; the rest is 'other'")
    ap.add_argument("--scenarios", nargs="+", choices=ed.SCENARIOS, help="use only these (default: all that exist)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    detection, stability = (json.loads(Path(p).read_text()) for p in TUM_SELECTION[args.model])
    selected, stab = detection["dev_selected"], stability["selected"]
    five = {selected[f]: GROUP_DIRECTIONS[selected[f]] for f in ed.MODEL_FAMILIES}

    df = load(args.runs, args.stability, args.model)
    df = df[df.split == "held-out"].reset_index(drop=True)  # on ETH3D: everything
    if args.scenarios:
        df = df[df.scenario_run.isin(args.scenarios)].reset_index(drop=True)
    cameras = load_cameras(args.cameras)
    df["_focal"] = [-focal_spread(cameras_of(cameras, g)[1]) for g in df.group_id]
    df["level"] = level_of(df)

    subsets = {"all sequences": df}
    rest = np.ones(len(df), bool)
    for item in args.subset:
        name, prefix = item.split("=")
        m = df.sequence.str.startswith(prefix).to_numpy()
        subsets[name], rest = df[m], rest & ~m
    if args.subset:
        subsets["other"] = df[rest]

    rows, fails = [], []
    for subset, part in subsets.items():
        for pool, d in pools_of(part).items():
            y, cl = d.fail.to_numpy(), d.cluster.to_numpy()
            rel = {NAMES[f]: orient(d[c].to_numpy(), GROUP_DIRECTIONS[c]) for f, c in selected.items()}
            rel["focal length spread"] = d["_focal"].to_numpy()
            rel["reverse pass"] = orient(d[stab].to_numpy(), STAB_DIRECTIONS[stab])
            rel["combination of five"] = rank_average(d, five)
            for score, r in rel.items():
                row = {"subset": subset, "pool": pool, "score": score, "groups": len(d), "failures": int(y.sum())}
                if 0 < y.sum() < len(y):
                    b = rel["images only"]
                    lo, hi = cluster_bootstrap(lambda i, r=r: auroc(y[i], r[i]), cl, args.n_boot)
                    dlo, dhi = cluster_bootstrap(lambda i, r=r: auroc(y[i], r[i]) - auroc(y[i], b[i]), cl, args.n_boot)
                    row.update(auroc=auroc(y, r), lo=lo, hi=hi, vs_images_only=auroc(y, r) - auroc(y, b),
                               vs_lo=dlo, vs_hi=dhi)
                rows.append(row)
        g = part.groupby("level").agg(groups=("fail", "size"), failures=("fail", "sum"), hidden=("hidden", "sum"),
                                      auc30_median=("auc30", "median"), abs_rel_median=("abs_rel_group", "median"))
        fails.append(g.reset_index().assign(subset=subset))
    table, failures = pd.DataFrame(rows), pd.concat(fails, ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "auroc.csv", index=False, float_format="%.4f")
    failures.to_csv(args.out / "failures.csv", index=False, float_format="%.4f")
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "scores_from_tum": {**selected, "reverse pass": stab},
            "fail": f"auc30 < {ed.FAIL_AUC}", "hidden": f"fail and abs_rel_group <= {ed.HIDDEN_ABSREL}", "repo": git_state()}
    (args.out / "eval.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 220)
    for subset in subsets:
        t = table[table.subset == subset]
        n = t.drop_duplicates("pool").set_index("pool")
        print(f"\n{args.model}, {subset}: failures / groups  " +
              "  ".join(f"{p} {int(r.failures)}/{int(r.groups)}" for p, r in n.iterrows()))
        if "auroc" in t:
            print(t.pivot(index="score", columns="pool", values="auroc")[list(n.index)].round(3).to_string())
    print(f"\nwrote {args.out}/auroc.csv, failures.csv, eval.json")


if __name__ == "__main__":
    main()
