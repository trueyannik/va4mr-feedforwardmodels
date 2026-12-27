"""Summary of ``run_view_removal.py``: does removing the least reliable image help? (CPU)

Reads ``<--removal>/<model>_<scenario>/removal.csv`` and prints, per scenario level and
removal rule:

- ``hit``: how often the rule removed the image that really was disturbed (levels with
  exactly one disturbed image);
- failures (AUC@30 < 0.7 over the remaining true images) before and after the removal,
  and how many groups were fixed or broken by it;
- median AUC@30 and depth error (AbsRel, group scale) before and after.

"Before" and "after" always refer to the same remaining images, so the comparison is
paired. Writes ``removal_summary.csv`` (all sequences and held-out) to ``--out``.

Example:
    python scripts/evaluate_view_removal.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEV = ["fr1_xyz", "fr1_desk"]
FAIL_AUC = 0.7
RULE_ORDER = ["oracle", "epipolar", "focal", "epipolar_focal", "support", "confidence", "order", "matches", "sharpness",
              "random"]


def load(removal: Path, model: str) -> pd.DataFrame:
    frames = []
    for path in sorted(removal.glob(f"{model}_*/removal.csv")):
        d = pd.read_csv(path)
        d["scenario_run"] = path.parent.name.removeprefix(f"{model}_")
        frames.append(d)
    if not frames:
        raise SystemExit(f"no removal.csv under {removal}")
    df = pd.concat(frames, ignore_index=True)

    def text(col: str) -> pd.Series:
        return df[col].fillna("").astype(str) if col in df else pd.Series("", index=df.index)

    px = df["info_blur_px"].map(lambda v: "" if pd.isna(v) else f"{v:g} px") if "info_blur_px" in df else ""
    blur = "blur " + text("info_blur_mode") + " " + px
    distr = "distractor " + text("info_distractor_kind") + " " + text("info_distractor_pos")
    df["level"] = np.where(df.scenario_run == "blur", blur, distr)
    df["level"] = df["level"].str.replace("none none", "none").str.replace("none 0 px", "none").str.strip()
    df["split"] = np.where(df.sequence.isin(DEV), "dev", "held-out")
    df["hit"] = df.removed_is_distractor | (df.removed_blur_px > 0)
    df["fail_before"] = df.auc30_before < FAIL_AUC
    df["fail_after"] = df.auc30_after < FAIL_AUC
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    levels = list(dict.fromkeys(df.sort_values(["scenario_run", "level"]).level))
    for level in levels:
        for rule in RULE_ORDER:
            d = df[(df.level == level) & (df.rule == rule)]
            if d.empty:
                continue
            one_disturbed = ("one" in level) or level.startswith("distractor") and "none" not in level
            rows.append({
                "level": level, "rule": rule, "groups": len(d),
                "hit": d.hit.mean() if one_disturbed else np.nan,
                "fail_before": int(d.fail_before.sum()), "fail_after": int(d.fail_after.sum()),
                "fixed": int((d.fail_before & ~d.fail_after).sum()), "broken": int((~d.fail_before & d.fail_after).sum()),
                "auc30_before": d.auc30_before.median(), "auc30_after": d.auc30_after.median(),
                "abs_rel_before": d.abs_rel_group_before.median(), "abs_rel_after": d.abs_rel_group_after.median(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--removal", default="results/removal")
    ap.add_argument("--model", default="vggt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--levels", default=None, help="only levels containing this text (e.g. 'first')")
    args = ap.parse_args()
    removal = Path(args.removal)
    out = Path(args.out or removal)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)

    df = load(removal, args.model)
    tables = []
    for split, d in [("all", df), ("held-out", df[df.split == "held-out"])]:
        t = summarise(d)
        t.insert(0, "split", split)
        tables.append(t)
        show = t if not args.levels else t[t.level.str.contains(args.levels)]
        print(f"\n=== {split} sequences ===")
        print(show.drop(columns="split").round(3).to_string(index=False))
    pd.concat(tables, ignore_index=True).to_csv(out / "removal_summary.csv", index=False, float_format="%.4f")
    print(f"\nwrote {out}/removal_summary.csv")


if __name__ == "__main__":
    main()
