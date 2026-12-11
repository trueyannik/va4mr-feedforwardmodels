"""Compare a :class:`Prediction` with the ground truth of its group."""

from __future__ import annotations

import numpy as np

from .data.groups import GroupData
from .metrics import depth_metrics, point_metrics, pose_metrics
from .models.base import Prediction


def evaluate_group(
    pred: Prediction,
    group: GroupData,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    min_baseline: float = 0.05,
) -> tuple[dict, list[dict]]:
    """Pose, depth and 3D point metrics for one group.

    Only views with ``group.eval_mask`` count (distractor views are excluded). Ground
    truth is brought to model resolution with ``pred.transform``. Pairs with a
    ground-truth baseline below ``min_baseline`` metres get no translation error: on
    the WP1 baseline, pairs 2-5 cm apart had 30-60° RTE even for good reconstructions.

    Returns:
        (group row, list of per-view rows) ready for a pandas DataFrame.
    """
    if pred.size != group.size:
        raise ValueError(f"prediction has {pred.size} views, group has {group.size}")
    tf = pred.transform
    gt_depth = np.stack([tf.apply_depth(d) for d in group.depth])
    gt_K = tf.apply_intrinsics(group.K)
    m = np.asarray(group.eval_mask, dtype=bool)
    idx = np.flatnonzero(m)

    pose_sum, pose_view = pose_metrics(pred.w2c[m], group.c2w[m], min_baseline=min_baseline)
    depth_sum, depth_view = depth_metrics(pred.depth[m], gt_depth[m], min_depth=min_depth, max_depth=max_depth)
    if pred.points is not None:
        pt_sum, pt_view = point_metrics(
            pred.points[m], gt_depth[m], gt_K[m], group.c2w[m], min_depth=min_depth, max_depth=max_depth
        )
    else:
        pt_sum, pt_view = {}, {}

    focal_err = np.abs(pred.K[:, [0, 1], [0, 1]] - gt_K[:, [0, 1], [0, 1]]) / gt_K[:, [0, 1], [0, 1]]
    focal_err = focal_err.mean(-1)  # (S,) mean of fx, fy relative error

    spec = group.spec
    row = {
        "group_id": spec.group_id,
        "sequence": spec.sequence,
        "scenario": spec.scenario,
        "model": pred.model,
        "n_eval_views": int(m.sum()),
        **pose_sum,
        **depth_sum,
        **pt_sum,
        "focal_err": float(focal_err[m].mean()),
        "n_views_model": int(group.size),
    }

    views = []
    pos = {v: k for k, v in enumerate(idx)}  # view index -> position among eval views
    for v in range(group.size):
        r = {
            "group_id": spec.group_id,
            "view": v,
            **group.view_info[v],  # sequence, timestamp, perturbation labels
            "is_eval": bool(m[v]),
            "focal_err": float(focal_err[v]),
        }
        if v in pos:
            k = pos[v]
            for d in (pose_view, depth_view, pt_view):
                r.update({name: float(arr[k]) for name, arr in d.items()})
        views.append(r)
    return row, views
