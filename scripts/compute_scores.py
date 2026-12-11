"""Compute the WP3 reliability scores for every group of a manifest (CPU, parallel).

Scores use only the prediction and the input images, never ground truth. Writes
``scores_groups.csv`` (one row per group), ``scores_views.csv`` (one row per view) and
``scores.json`` (settings, code version). Join them with ``evaluate.py``'s
``groups.csv`` / ``views.csv`` on ``group_id`` (and ``view``); put both in the same
folder so the scores and errors come from the same predictions.

Examples:
    python scripts/compute_scores.py --manifest results/manifests/wp2_blur.jsonl \
        --pred-dir outputs/preds/vggt_wp2_blur --out results/wp3/vggt_blur

    # check against known answers: the oracle with injected rotation noise
    python scripts/compute_scores.py --manifest outputs/manifests/clean_fr1_xyz.jsonl \
        --model oracle --rot-deg 2 --out outputs/scores/oracle_r2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one worker process per core: keep numpy/BLAS single-threaded (must be set before numpy loads)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from va4mr.data.groups import SequenceCache, load_group, read_manifest  # noqa: E402
from va4mr.data.tum import DEFAULT_DATA_ROOT  # noqa: E402
from va4mr.models import OracleModel, OracleNoise, Prediction  # noqa: E402
from va4mr.provenance import git_state  # noqa: E402
from va4mr.scores import compute_scores  # noqa: E402

_STATE: dict = {}


def _init(args: argparse.Namespace, undistort: bool) -> None:
    cv2.setNumThreads(1)  # one process per core; no nested threading
    _STATE["args"] = args
    _STATE["seqs"] = SequenceCache(args.data_root, undistort=undistort)
    if args.model == "oracle":
        _STATE["oracle"] = OracleModel(OracleNoise(rot_deg=args.rot_deg, trans_rel=args.trans_rel,
                                                   depth_rel=args.depth_rel))


def _score(spec):
    args = _STATE["args"]
    path = Path(args.pred_dir or "") / f"{spec.group_id}.npz"
    if args.model != "oracle" and not path.exists():
        return spec.group_id, None, None
    group = load_group(spec, _STATE["seqs"])
    pred = _STATE["oracle"].predict(group) if args.model == "oracle" else Prediction.load(path)
    t0 = time.perf_counter()
    g, views = compute_scores(pred, group.images, thr_px=args.thr_px, min_matches=args.min_matches)
    row = {"group_id": spec.group_id, "sequence": spec.sequence, "scenario": spec.scenario, "n_views_model": pred.size,
           **g, "score_s": time.perf_counter() - t0}
    for v in views:
        v["group_id"] = spec.group_id
    return spec.group_id, row, views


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
    ap.add_argument("--undistort", action="store_true", help="oracle only; with --pred-dir read from run.json")
    ap.add_argument("--thr-px", type=float, default=3.0, help="epipolar inlier threshold (pixels, model resolution)")
    ap.add_argument("--min-matches", type=int, default=15, help="pairs with fewer SIFT matches are skipped")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: one per CPU)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t_start = time.perf_counter()

    specs = read_manifest(args.manifest)
    undistort = args.undistort
    if args.pred_dir and (Path(args.pred_dir) / "run.json").exists():
        undistort = json.loads((Path(args.pred_dir) / "run.json").read_text()).get("undistort", False)

    rows, view_rows, missing = [], [], []
    workers = args.workers or os.cpu_count()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(args, undistort)) as ex:
        for gid, row, views in tqdm(ex.map(_score, specs, chunksize=2), total=len(specs), desc="scores"):
            if row is None:
                missing.append(gid)
                continue
            rows.append(row)
            view_rows += views

    if missing:
        print(f"warning: {len(missing)} groups have no prediction (first: {missing[0]})")
    if not rows:
        raise SystemExit("nothing scored")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = pd.DataFrame(rows)
    groups.to_csv(out / "scores_groups.csv", index=False)
    views = pd.DataFrame(view_rows)
    views.insert(0, "group_id", views.pop("group_id"))
    views.to_csv(out / "scores_views.csv", index=False)
    info = {
        "manifest": str(args.manifest), "pred_dir": args.pred_dir, "model": args.model,
        "oracle_noise": {"rot_deg": args.rot_deg, "trans_rel": args.trans_rel, "depth_rel": args.depth_rel}
        if args.model == "oracle" else None,
        "undistort": undistort, "thr_px": args.thr_px, "min_matches": args.min_matches,
        "n_groups": len(groups), "n_missing": len(missing), "workers": workers,
        "total_s": time.perf_counter() - t_start, "repo": git_state(),
    }
    (out / "scores.json").write_text(json.dumps(info, indent=2))
    cols = [c for c in ("dconf_mean", "dp_agree", "mv_agree", "epi_inlier", "epi_sampson", "ref_rot_err",
                        "in_matches_min", "in_sharpness_min") if c in groups]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200, "display.max_columns", 20):
        print(groups.groupby("sequence")[cols].median())
    print(f"wrote {len(groups)} groups to {out}/ (scores_groups.csv, scores_views.csv, scores.json)")


if __name__ == "__main__":
    main()
