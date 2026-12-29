#!/usr/bin/env python3
"""Is the test fair to the reverse pass?

In the added-image groups the non-matching image is in first or in middle position, never
last. First is the case that VGGT fails and that the reversed order repairs, so the reverse
pass sees a large disagreement and is right. With the image in last position it is the
other way round: the prediction is fine, the reversed run breaks, and the disagreement is
just as large. This case was missing. It needs no new model run: the reversed run of a
group with the image first *is* the run of a group with the image last. Its label comes
from the reversed run, the score is the same number.

Compared with the focal length spread, the only other score that can be computed for the
reversed run from the stored cameras. All other scores need the images.

    python scripts/check_reverse_pass.py | tee results/eth3d/reverse_pass_check.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_detection as ed  # noqa: E402
from evaluate_stability import load  # noqa: E402
from evaluate_transfer import TUM_SELECTION  # noqa: E402

from va4mr.detection import auroc, cluster_bootstrap, orient  # noqa: E402
from va4mr.scores import GROUP_DIRECTIONS  # noqa: E402
from va4mr.scores.focal import focal_spread  # noqa: E402
from va4mr.scores.order_stability import STAB_DIRECTIONS  # noqa: E402

SCENARIOS = ("clean", "blur", "distractor")
RUNS = {("vggt", "TUM"): "results/wp3", ("pi3", "TUM"): "results/pi3", ("vggt", "ETH3D"): "results/eth3d", ("pi3", "ETH3D"): "results/eth3d"}
STAB = {"TUM": Path("results/stability"), "ETH3D": Path("results/eth3d/stability")}


def groups_of(model: str, data: str, stab: str) -> pd.DataFrame:
    d = load(Path(RUNS[model, data]), STAB[data], model)
    d = d[(d.split == "held-out") & ~d.is_control & d.scenario_run.isin(SCENARIOS)].reset_index(drop=True)
    focal = {}
    for sc in SCENARIOS:
        with np.load(STAB[data] / f"{model}_{sc}" / "poses.npz") as z:
            for g, n, a, b in zip(z["group_ids"], z["n_views"], z["K_fwd"], z["K_rev"]):
                focal[str(g)] = (-focal_spread(a[:n]), -focal_spread(b[:n]))
    d["focal"], d["focal_rev"] = zip(*(focal[g] for g in d.group_id))
    d["reverse"] = orient(d[stab].to_numpy(), STAB_DIRECTIONS[stab])
    d["fail_rev"] = d.auc30_rev < ed.FAIL_AUC
    return d


def line(name: str, d: pd.DataFrame) -> None:
    y, c, r, f = d.fail.to_numpy(bool), d.cluster.to_numpy(), d.reverse.to_numpy(), d.focal.to_numpy()
    ci = lambda fn: "[{:.2f}, {:.2f}]".format(*cluster_bootstrap(fn, c, 1000))  # noqa: E731
    print(f"  {name:36s} {len(d):4d} groups {y.sum():3d} failed   reverse pass {auroc(y, r):.2f} {ci(lambda i: auroc(y[i], r[i]))}"
          f"   focal spread {auroc(y, f):.2f} {ci(lambda i: auroc(y[i], f[i]))}"
          f"   difference {auroc(y, r) - auroc(y, f):+.2f} {ci(lambda i: auroc(y[i], r[i]) - auroc(y[i], f[i]))}")


def main() -> None:
    for model, data in RUNS:
        det, stability = (json.loads(Path(p).read_text()) for p in TUM_SELECTION[model])
        d = groups_of(model, data, stability["selected"])
        first = (d.scenario_run == "distractor") & (d.info_distractor_pos == "first")
        mirrored = d.assign(fail=d.fail_rev, focal=d.focal_rev)
        print(f"\n{model}, {data} ({stability['selected']})")
        line("as tested (image first or middle)", d)
        line("plus the image in last position", pd.concat([d, mirrored[first]], ignore_index=True))
        line("every group in both orders", pd.concat([d, mirrored], ignore_index=True))
        line("without image in first position", d[~first])
        rest = d[~first]
        others = {f: auroc(rest.fail.to_numpy(), orient(rest[c].to_numpy(), GROUP_DIRECTIONS[c])) for f, c in det["dev_selected"].items()}
        print("  all other scores, without image in first position: " + ", ".join(f"{k} {v:.2f}" for k, v in others.items()))
        last = mirrored[first]
        print(f"  image last: {int(last.fail.sum())} of {len(last)} fail, median disagreement {d[first][stability['selected']].median():.3g} deg"
              f" (clean groups: {d[d.scenario_run == 'clean'][stability['selected']].median():.3g} deg)")


if __name__ == "__main__":
    main()
