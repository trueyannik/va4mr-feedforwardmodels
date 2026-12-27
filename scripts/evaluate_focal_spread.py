"""How well does the focal length spread detect failures, compared with the epipolar check?

The score is defined in ``va4mr.scores.focal``. Labels, held-out split, pools and bootstrap
are those of WP4 (``evaluate_detection.py``). The coefficient of variation over all images
is listed as well, to show the effect of leaving one image out.

VGGT predicts a focal length per image. For π³ it is fitted to the predicted points
(``geometry.fit_intrinsics``).

    python scripts/evaluate_focal_spread.py

Reads ``results/cameras/<model>.npz`` and the result tables of WP3 and WP4, no GPU or images
needed. Writes ``results/focal_spread/auroc.csv``. ``minus_epipolar`` is the difference to the
AUROC of the epipolar check. All intervals are 95% bootstrap intervals over base groups.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from evaluate_detection import load

from va4mr.cameras import cameras_of, load_cameras
from va4mr.detection import auroc, cluster_bootstrap, orient
from va4mr.scores import GROUP_DIRECTIONS
from va4mr.scores.focal import coefficient_of_variation, focal_lengths, focal_spread

MODELS = {"vggt": ("results/wp3", "results/wp4"), "pi3": ("results/pi3", "results/pi3/wp4")}


def pools(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The columns of the report table. Scenarios include their undisturbed controls, as in WP4."""
    pooled = df[~df.is_control]
    return {
        "all": pooled,
        "hidden": pooled[~pooled.fail | pooled.hidden],
        "distractor": df[df.scenario_run == "distractor"],
        "blur": df[df.scenario_run == "blur"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", type=Path, default=Path("results/cameras"))
    ap.add_argument("--out", type=Path, default=Path("results/focal_spread"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    rows = []
    for model, (runs, wp4) in MODELS.items():
        df = load(Path(runs), model)
        cameras = load_cameras(args.cameras / f"{model}.npz")
        K = [cameras_of(cameras, g)[1] for g in df.group_id]
        selected = json.loads((Path(wp4) / "detection.json").read_text())["dev_selected"]
        df["focal spread"] = [-focal_spread(k) for k in K]  # higher = more reliable
        df["focal CoV, all images"] = [-coefficient_of_variation(focal_lengths(k)) for k in K]
        for name, family in (("epipolar check", "epipolar"), ("images only", "input-only")):
            column = selected[family]
            df[name] = orient(df[column].to_numpy(), GROUP_DIRECTIONS[column])
        for split in ("dev", "held-out"):
            for pool, d in pools(df[df.split == split]).items():
                y, c, epipolar = d.fail.to_numpy(), d.cluster.to_numpy(), d["epipolar check"].to_numpy()
                for score in ("focal spread", "focal CoV, all images", "epipolar check", "images only"):
                    r = d[score].to_numpy()
                    lo, hi = cluster_bootstrap(lambda i: auroc(y[i], r[i]), c, args.n_boot)
                    d_lo, d_hi = cluster_bootstrap(lambda i: auroc(y[i], r[i]) - auroc(y[i], epipolar[i]), c, args.n_boot)
                    rows.append({"model": model, "split": split, "pool": pool, "score": score, "groups": len(d), "failures": int(y.sum()),
                                 "auroc": auroc(y, r), "auroc_lo": lo, "auroc_hi": hi,
                                 "minus_epipolar": auroc(y, r) - auroc(y, epipolar), "minus_epipolar_lo": d_lo, "minus_epipolar_hi": d_hi})
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "auroc.csv", index=False, float_format="%.4f")
    for model in MODELS:
        for split in ("dev", "held-out"):
            t = table[(table.model == model) & (table.split == split)]
            print(f"\n{model}, {split} sequences: AUROC")
            print(t.pivot(index="score", columns="pool", values="auroc")[["all", "hidden", "distractor", "blur"]].round(3).to_string())
    print(f"\nwrote {args.out}/auroc.csv")


if __name__ == "__main__":
    main()
