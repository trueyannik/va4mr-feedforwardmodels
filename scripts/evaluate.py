"""Evaluate predictions against TUM ground truth.

Predictions come either from cached ``.npz`` files written by ``run_inference.py``
(``--pred-dir``) or from the ground-truth oracle computed on the fly (``--model oracle``).

Examples:
    # check the evaluation code: zero noise must give ~zero error
    python scripts/evaluate.py --manifest outputs/manifests/clean_dev.jsonl --model oracle

    # oracle with injected noise
    python scripts/evaluate.py --manifest ... --model oracle --rot-deg 2 --depth-rel 0.05

    # cached VGGT predictions
    python scripts/evaluate.py --manifest ... --pred-dir outputs/preds/vggt_clean_dev
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.evaluation import evaluate_group
from va4mr.models import OracleModel, OracleNoise, Prediction
from va4mr.provenance import git_state

SUMMARY_COLS = [
    "rre_mean", "rte_mean", "auc5", "auc30", "ate_rmse",
    "abs_rel", "abs_rel_group", "delta1_group", "scale_spread", "pt_err_median", "pt_err_rel", "focal_err",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred-dir", help="folder with <group_id>.npz predictions")
    src.add_argument("--model", choices=["oracle"], help="compute predictions on the fly")
    ap.add_argument("--rot-deg", type=float, default=0.0, help="oracle rotation noise")
    ap.add_argument("--trans-rel", type=float, default=0.0, help="oracle translation noise")
    ap.add_argument("--depth-rel", type=float, default=0.0, help="oracle depth noise")
    ap.add_argument("--undistort", action="store_true",
                    help="oracle only: undistorted fr1/fr2 images with the calibrated K. "
                    "With --pred-dir the setting is read from <pred-dir>/run.json")
    ap.add_argument("--min-baseline", type=float, default=0.05,
                    help="metres; pairs closer than this get no translation error (WP1 used 0.02)")
    ap.add_argument("--out", default=None, help="output folder (default outputs/eval/<name>)")
    args = ap.parse_args()
    t_start = time.perf_counter()

    specs = read_manifest(args.manifest)
    undistort = args.undistort
    if args.pred_dir and (Path(args.pred_dir) / "run.json").exists():
        # ground truth must be loaded exactly like the images the model saw
        undistort = json.loads((Path(args.pred_dir) / "run.json").read_text()).get("undistort", False)
    seqs = SequenceCache(args.data_root, undistort=undistort)
    print(f"intrinsics mode: {'undistorted (calibrated K)' if undistort else 'raw (ROS default K for fr1/fr2)'}")
    if args.model == "oracle":
        model = OracleModel(OracleNoise(rot_deg=args.rot_deg, trans_rel=args.trans_rel, depth_rel=args.depth_rel))
        run_name = f"oracle_r{args.rot_deg:g}_t{args.trans_rel:g}_d{args.depth_rel:g}"
    else:
        pred_dir = Path(args.pred_dir)
        run_name = pred_dir.name
    out = Path(args.out or f"outputs/eval/{run_name}__{Path(args.manifest).stem}")

    group_rows, view_rows, missing = [], [], []
    for spec in tqdm(specs, desc="evaluate"):
        if args.model == "oracle":
            group = load_group(spec, seqs)
            pred = model.predict(group)
        else:
            path = pred_dir / f"{spec.group_id}.npz"
            if not path.exists():
                missing.append(spec.group_id)
                continue
            group = load_group(spec, seqs)
            pred = Prediction.load(path)
        row, views = evaluate_group(pred, group, min_baseline=args.min_baseline)
        row.update({f"info_{k}": v for k, v in spec.info.items() if not isinstance(v, (list, dict))})
        group_rows.append(row)
        view_rows += views

    if missing:
        print(f"warning: {len(missing)} groups have no prediction (first: {missing[0]})")
    if not group_rows:
        raise SystemExit("nothing evaluated")
    out.mkdir(parents=True, exist_ok=True)
    groups = pd.DataFrame(group_rows)
    groups.to_csv(out / "groups.csv", index=False)
    pd.DataFrame(view_rows).to_csv(out / "views.csv", index=False)

    cols = [c for c in SUMMARY_COLS if c in groups]
    summary = summarize(groups, cols)
    summary.to_csv(out / "summary.csv")
    info = {
        "manifest": str(args.manifest),
        "pred_dir": args.pred_dir,
        "model": args.model,
        "undistort": undistort,
        "min_baseline": args.min_baseline,
        "n_groups": len(groups),
        "n_missing": len(missing),
        "total_s": time.perf_counter() - t_start,
        "repo": git_state(),
    }
    (out / "eval.json").write_text(json.dumps(info, indent=2))
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(summary.xs("median", axis=1, level=1).T)
    print(f"wrote {len(groups)} groups to {out}/ (groups.csv, views.csv, summary.csv, eval.json)")


def summarize(groups: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean and median per sequence and over all groups (rows), per metric (columns)."""
    per_seq = groups.groupby("sequence")[cols].agg(["mean", "median"])
    overall = groups[cols].agg(["mean", "median"]).unstack().to_frame("all").T
    out = pd.concat([per_seq, overall])
    out.insert(0, ("n_groups", ""), [*groups.groupby("sequence").size(), len(groups)])
    return out


if __name__ == "__main__":
    main()
