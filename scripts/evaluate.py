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
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.evaluation import evaluate_group
from va4mr.models import OracleModel, OracleNoise, Prediction

SUMMARY_COLS = [
    "rre_mean", "rte_mean", "auc5", "auc30", "ate_rmse",
    "abs_rel", "abs_rel_group", "delta1_group", "scale_spread", "pt_err_median", "focal_err",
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
    ap.add_argument("--out", default=None, help="output folder (default outputs/eval/<name>)")
    args = ap.parse_args()

    specs = read_manifest(args.manifest)
    seqs = SequenceCache(args.data_root)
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
        row, views = evaluate_group(pred, group)
        row.update({f"info_{k}": v for k, v in spec.info.items()})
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
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(groups.groupby(["sequence", "scenario"])[cols].mean().T)
    print(f"wrote {len(groups)} groups to {out}/")


if __name__ == "__main__":
    main()
