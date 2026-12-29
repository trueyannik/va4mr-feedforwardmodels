#!/usr/bin/env python3
"""Do the image matches agree with the true or with the predicted cameras?

A group counts as a failure if the predicted poses are far from the true ones. This only
means that the model is wrong if the true poses are right. For every group, the share of
SIFT matches within 1 px of the epipolar geometry (Sampson distance) is computed twice, with
the true and with the predicted cameras, on the same matches (matching as in the epipolar
check). If a group fails and the matches fit the true cameras better, the model is wrong.

    python scripts/check_true_poses.py --data-root data/eth3d_slam --model vggt --manifest results/eth3d/manifests/clean.jsonl \
        --cameras results/eth3d/cameras/vggt_clean.npz --groups results/eth3d/vggt_clean/groups.csv \
        --out results/eth3d/true_poses_vggt.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from va4mr.cameras import cameras_of, load_cameras
from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.image_ops import pi3_resize_transform, vggt_crop_transform
from va4mr.scores.image_scores import fundamental_from_pose, match_features, sampson_distance, sift_features, to_gray

MIN_MATCHES = 15


def work(job: tuple) -> list[dict]:
    import cv2

    cv2.setNumThreads(1)
    data_root, model, items = job
    transform = {"vggt": vggt_crop_transform, "pi3": pi3_resize_transform}[model]  # each model has its own image size
    seqs, rows = SequenceCache(data_root), []
    for spec, w2c, K in items:
        g = load_group(spec, seqs)
        h, w = g.images[0].shape[:2]
        tf = transform(w, h)
        K_true = tf.apply_intrinsics(g.K)
        feat = [sift_features(to_gray(tf.apply_image(im))) for im in g.images]
        views = np.flatnonzero(g.eval_mask)
        true, pred = [], []
        for a, i in enumerate(views):
            for j in views[a + 1 :]:
                p, q = match_features(feat[i], feat[j])
                if len(p) < MIN_MATCHES:
                    continue
                x, y = feat[i].kp[p], feat[j].kp[q]
                rel = np.linalg.inv(g.c2w[j]) @ g.c2w[i]
                true.append(sampson_distance(fundamental_from_pose(K_true[i], K_true[j], rel), x, y))
                pred.append(sampson_distance(fundamental_from_pose(K[i], K[j], w2c[j] @ np.linalg.inv(w2c[i])), x, y))
        t, p = (np.concatenate(v) if v else np.full(1, np.nan) for v in (true, pred))
        rows.append({"group_id": spec.group_id, "sequence": spec.sequence, "matches": 0 if np.isnan(t[0]) else len(t),
                     "true_1px": np.mean(t < 1), "pred_1px": np.mean(p < 1), "true_median_px": np.median(t), "pred_median_px": np.median(p),
                     "f_true": K_true[0, 0, 0], "f_pred": np.median(K[:, 0, 0])})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", choices=["vggt", "pi3"], required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cams = load_cameras(args.cameras)
    items = [(s, *cameras_of(cams, s.group_id)) for s in read_manifest(args.manifest)]
    jobs = [(args.data_root, args.model, items[k : k + 8]) for k in range(0, len(items), 8)]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(work, jobs) for r in rows])
    df = df.merge(pd.read_csv(args.groups)[["group_id", "auc30", "rre_median", "rte_median"]], on="group_id", validate="one_to_one")
    df["fail"] = df.auc30 < 0.7
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.4f")
    df["true_better"] = df.true_1px > df.pred_1px
    print(df.groupby(["sequence", "fail"]).agg(groups=("fail", "size"), true_1px=("true_1px", "median"), pred_1px=("pred_1px", "median"),
          true_better=("true_better", "sum"), f_true=("f_true", "median"), f_pred=("f_pred", "median"), rre=("rre_median", "median"),
          rte=("rte_median", "median"), matches=("matches", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
