"""Depth and 3D point metrics for a group of views.

Predicted depth is up to an unknown scale, so it is aligned to ground truth first:

- *per-view*: each view gets its own median scale (standard monocular protocol);
- *group*: one median scale for all views. A model with good per-view depth but
  inconsistent scale across views does well per-view and badly per-group.

The 3D point error aligns the predicted world point map to ground-truth world points
with one Sim(3) (pixels correspond, so no matching is needed) and measures per-pixel
Euclidean error in metres. ``pt_err_rel`` divides the median error by the median
ground-truth depth, so scenes at different distances are comparable (in metres, fr3
had 10 cm error at the same relative accuracy as fr1).
"""

from __future__ import annotations

import numpy as np

from ..geometry import apply_sim3, depth_to_world, umeyama


def valid_mask(gt_depth: np.ndarray, pred_depth: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
    return (
        np.isfinite(gt_depth)
        & (gt_depth > min_depth)
        & (gt_depth < max_depth)
        & np.isfinite(pred_depth)
        & (pred_depth > 1e-8)
    )


def _abs_rel_delta(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    abs_rel = float(np.mean(np.abs(pred - gt) / gt))
    ratio = np.maximum(pred / gt, gt / pred)
    return abs_rel, float(np.mean(ratio < 1.25))


def depth_metrics(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Depth metrics for (S, H, W) predicted and ground-truth depth at the same resolution.

    Returns:
        (summary dict, per-view dict of (S,) arrays)
    """
    pred_depth = np.asarray(pred_depth, dtype=np.float64)
    gt_depth = np.asarray(gt_depth, dtype=np.float64)
    S = gt_depth.shape[0]
    masks = valid_mask(gt_depth, pred_depth, min_depth, max_depth)

    per_view = {k: np.full(S, np.nan) for k in ("abs_rel", "delta1", "scale", "abs_rel_group", "delta1_group", "valid_frac")}
    ratios_all = []
    for v in range(S):
        m = masks[v]
        per_view["valid_frac"][v] = m.mean()
        if m.sum() < 10:
            continue
        r = gt_depth[v][m] / pred_depth[v][m]
        ratios_all.append(r)
        s = np.median(r)
        per_view["scale"][v] = s
        per_view["abs_rel"][v], per_view["delta1"][v] = _abs_rel_delta(s * pred_depth[v][m], gt_depth[v][m])

    summary: dict[str, float] = {}
    if not ratios_all:
        return {"abs_rel": np.nan, "delta1": np.nan, "abs_rel_group": np.nan, "delta1_group": np.nan, "scale_spread": np.nan}, per_view

    s_group = float(np.median(np.concatenate(ratios_all)))
    for v in range(S):
        m = masks[v]
        if m.sum() < 10:
            continue
        per_view["abs_rel_group"][v], per_view["delta1_group"][v] = _abs_rel_delta(
            s_group * pred_depth[v][m], gt_depth[v][m]
        )
    # pixel-weighted group metrics
    pg = s_group * pred_depth[masks]
    gg = gt_depth[masks]
    summary["abs_rel_group"], summary["delta1_group"] = _abs_rel_delta(pg, gg)
    summary["abs_rel"] = float(np.nanmean(per_view["abs_rel"]))
    summary["delta1"] = float(np.nanmean(per_view["delta1"]))
    # std of log per-view scales: 0 when all views agree on scale
    log_s = np.log(per_view["scale"][np.isfinite(per_view["scale"])])
    summary["scale_spread"] = float(np.std(log_s)) if log_s.size > 1 else 0.0
    return summary, per_view


def point_metrics(
    pred_points: np.ndarray,
    gt_depth: np.ndarray,
    gt_K: np.ndarray,
    gt_c2w: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    max_align_points: int = 100_000,
    accuracy_threshold: float = 0.05,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Per-pixel 3D error after one Sim(3) alignment of the whole group.

    Args:
        pred_points: (S, H, W, 3) predicted world points (any gauge / scale).
        gt_depth: (S, H, W) ground-truth depth at the same resolution, 0 = invalid.
        gt_K: (S, 3, 3) ground-truth intrinsics at that resolution.
        gt_c2w: (S, 4, 4) ground-truth camera-to-world poses.
        max_align_points: subsample (deterministically) for the Umeyama fit.
        accuracy_threshold: metres; reports the fraction of pixels closer than this.
    """
    pred_points = np.asarray(pred_points, dtype=np.float64)
    gt_pts = depth_to_world(gt_depth, gt_K, gt_c2w)
    S = gt_depth.shape[0]
    m = np.isfinite(gt_depth) & (gt_depth > min_depth) & (gt_depth < max_depth) & np.all(np.isfinite(pred_points), -1)
    per_view = {k: np.full(S, np.nan) for k in ("pt_err_median", "pt_err_mean", "pt_err_rel", "pt_acc")}
    if m.sum() < 10:
        nan = float("nan")
        return {"pt_err_median": nan, "pt_err_mean": nan, "pt_err_rel": nan, "pt_acc": nan, "pt_scale": nan}, per_view
    src = pred_points[m]
    dst = gt_pts[m]
    step = max(1, len(src) // max_align_points)
    s, R, t = umeyama(src[::step], dst[::step], with_scale=True)
    err = np.linalg.norm(apply_sim3(src, s, R, t) - dst, axis=-1)

    err_map = np.full(gt_depth.shape, np.nan)
    err_map[m] = err
    for v in range(S):
        e = err_map[v][np.isfinite(err_map[v])]
        if e.size:
            per_view["pt_err_median"][v] = np.median(e)
            per_view["pt_err_mean"][v] = e.mean()
            per_view["pt_err_rel"][v] = np.median(e) / np.median(gt_depth[v][m[v]])
            per_view["pt_acc"][v] = (e < accuracy_threshold).mean()
    summary = {
        "pt_err_median": float(np.median(err)),
        "pt_err_mean": float(np.mean(err)),
        "pt_err_rel": float(np.median(err) / np.median(gt_depth[m])),
        "pt_acc": float(np.mean(err < accuracy_threshold)),
        "pt_scale": float(s),
    }
    return summary, per_view
