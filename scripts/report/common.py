"""Shared code of the report scripts.

Everything is computed from the committed result tables, with the project's own code for
the failure labels, the held-out split, the score selection, AUROC and the bootstrap.
All scripts are run from the root of the repository and write to ``outputs/report``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from va4mr.detection import orient, rank_average
from va4mr.scores import GROUP_DIRECTIONS

sys.path.append(str(Path(__file__).resolve().parents[1]))  # scripts/, for the WP4 definitions
from evaluate_detection import load

MODELS = {"vggt": ("results/wp3", "results/wp4"), "pi3": ("results/pi3", "results/pi3/wp4")}
FAMILIES = ["epipolar", "two-view ref.", "depth-point", "confidence", "multi-view"]  # the names used in detection.json
HELD_OUT = ["fr1_desk2", "fr1_room", "fr2_desk", "fr3_long_office_household"]


def arguments(description: str, **extra) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/report"), help="folder for tables and figures")
    for name, options in extra.items():
        ap.add_argument(f"--{name.replace('_', '-')}", **options)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return args


class Results:
    """Errors, scores, labels and score selection of one model."""

    def __init__(self, model: str):
        runs, wp4 = MODELS[model]
        self.model = model
        self.directions = GROUP_DIRECTIONS
        self.groups = load(Path(runs), model)  # one row per group, all scenarios
        self.selected = json.loads((Path(wp4) / "detection.json").read_text())["dev_selected"]
        self.detection = pd.read_csv(Path(wp4) / "detection_groups.csv")

    # -- subsets --
    def scenario(self, name: str) -> pd.DataFrame:
        return self.groups[self.groups.scenario_run == name]

    def blur(self, px: float, mode: str = "all") -> pd.DataFrame:
        d = self.scenario("blur")
        return d[d.info_blur_mode == "none"] if px == 0 else d[(d.info_blur_mode == mode) & (d.info_blur_px == px)]

    def distractor(self, kind: str, position: str = "none") -> pd.DataFrame:
        d = self.scenario("distractor")
        return d[(d.info_distractor_kind == kind) & (d.info_distractor_pos == position)]

    def held_out(self, scenario: str | None = None) -> pd.DataFrame:
        """Held-out groups: all scenarios without the duplicated controls, or one with its controls (as in WP4)."""
        d = self.groups[self.groups.split == "held-out"]
        return d[~d.is_control] if scenario is None else d[d.scenario_run == scenario]

    # -- scores, oriented so that higher means more reliable --
    def score(self, df: pd.DataFrame, family: str) -> np.ndarray:
        if family == "combined":
            columns = [self.selected[f] for f in FAMILIES]
            return np.asarray(rank_average(df, {c: self.directions[c] for c in columns}))
        column = self.selected[family]
        return np.asarray(orient(df[column].to_numpy(), self.directions[column]))

    def table_value(self, family: str, label: str, pool: str) -> tuple[float, float, float]:
        """AUROC and 95% interval from the committed WP4 table."""
        score = "combo_dev" if family == "combined" else self.selected[family]
        d = self.detection
        r = d[(d.split == "held-out") & (d.pool == pool) & (d.label == label) & (d.score == score)].iloc[0]
        return r.auroc, r.auroc_lo, r.auroc_hi


def wilson(k: int, n: int) -> tuple[float, float]:
    from scipy.stats import binomtest

    ci = binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return ci.low, ci.high
