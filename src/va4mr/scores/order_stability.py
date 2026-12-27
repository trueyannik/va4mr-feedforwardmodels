"""Order stability: does the reconstruction depend on which image comes first?

VGGT expresses every camera in the frame of its first image (the reference view). The
model is run twice on the same images, once in the given order and once reversed, so
the first image of one pass is the last image of the other. If the result does not
depend on the reference view, both passes give the same relative poses.

The score is the disagreement between the two passes. It needs no ground truth, no
images and no feature matches, only a second forward pass. It does not know which view
(if any) is a distractor: all pairs of all views count, and the group value is a
median over pairs, so the pairs of one unrelated view do not dominate it.

For a model without a reference view (π³) both passes agree by construction, and the
score carries no information.

Per pair (i, j), with the relative pose ``T_ij`` of each pass (gauge-free):

- ``rot``: angle between the two relative rotations (degrees);
- ``trans``: angle between the two relative translation directions (degrees). The
  direction of a very short baseline is noise, so it only counts if the baseline is
  at least ``min_baseline_rel`` times the median predicted depth in *at least one*
  pass. (If one pass sees a real baseline and the other almost none, the passes
  disagree, and the noisy direction says so.) The ground-truth 5 cm limit of the error
  metric corresponds to about 3% of the scene depth in TUM;
- ``pose``: the larger of the two, like the error behind AUC@30.

Columns keep their natural meaning; :data:`STAB_DIRECTIONS` gives the orientation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..data.groups import GroupData
from ..geometry import angle_between_deg, rotation_angle_deg
from ..metrics.pose import all_pairs, relative_poses

# +1: higher = more reliable, -1: lower = more reliable
STAB_DIRECTIONS: dict[str, int] = {
    "stab_pose_median": -1,
    "stab_pose_mean": -1,
    "stab_rot_median": -1,
    "stab_rot_mean": -1,
    "stab_trans_median": -1,
    "stab_trans_mean": -1,
    "stab_agree30": +1,
    "stab_view_max": -1,
    "stab_baseline_logratio": -1,
}


def reverse_group(group: GroupData) -> GroupData:
    """The same group with its views in reverse order (images and ground truth alike)."""
    idx = np.arange(group.size)[::-1]
    return replace(
        group,
        images=[group.images[i] for i in idx],
        depth=group.depth[idx],
        K=group.K[idx],
        c2w=group.c2w[idx],
        eval_mask=np.asarray(group.eval_mask)[idx],
        view_info=[group.view_info[i] for i in idx],
    )


def depth_scale(depth_median_per_view: np.ndarray) -> float:
    """One length scale per pass: the median over views of each view's median predicted depth."""
    d = np.asarray(depth_median_per_view, dtype=np.float64)
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else float("nan")


def pair_disagreement(
    w2c_a: np.ndarray,
    w2c_b: np.ndarray,
    scale_a: float = float("nan"),
    scale_b: float = float("nan"),
    min_baseline_rel: float = 0.03,
) -> dict[str, np.ndarray]:
    """Per-pair disagreement of two passes over the same views (same view order).

    Args:
        w2c_a, w2c_b: (S, 4, 4) predicted world-to-camera poses, any gauge and scale.
        scale_a, scale_b: length scale of each pass (:func:`depth_scale`). Without them
            every pair gets a translation angle.

    Returns:
        arrays over pairs (i < j): ``pairs``, ``rot``, ``trans`` (NaN if the baseline is
        too short in both passes), ``pose``, ``baseline_logratio``.
    """
    w2c_a = np.asarray(w2c_a, dtype=np.float64)
    w2c_b = np.asarray(w2c_b, dtype=np.float64)
    if w2c_a.shape != w2c_b.shape:
        raise ValueError(f"passes have different shapes: {w2c_a.shape} vs {w2c_b.shape}")
    pairs = all_pairs(len(w2c_a))
    Ta, Tb = relative_poses(w2c_a, pairs), relative_poses(w2c_b, pairs)
    rot = rotation_angle_deg(np.swapaxes(Ta[:, :3, :3], -1, -2) @ Tb[:, :3, :3])
    ta, tb = Ta[:, :3, 3], Tb[:, :3, 3]
    trans = angle_between_deg(ta, tb)
    ba, bb = np.linalg.norm(ta, axis=-1), np.linalg.norm(tb, axis=-1)
    logratio = np.full(len(pairs), np.nan)
    if np.isfinite(scale_a) and np.isfinite(scale_b) and scale_a > 0 and scale_b > 0:
        ra, rb = ba / scale_a, bb / scale_b
        trans = np.where(np.fmax(ra, rb) >= min_baseline_rel, trans, np.nan)
        ok = (ra > 1e-9) & (rb > 1e-9) & (np.fmax(ra, rb) >= min_baseline_rel)
        logratio[ok] = np.abs(np.log(ra[ok] / rb[ok]))
    return {"pairs": pairs, "rot": rot, "trans": trans, "pose": np.fmax(rot, trans), "baseline_logratio": logratio}


def _nan(fn, x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(fn(x)) if x.size else float("nan")


def order_disagreement(
    w2c_fwd: np.ndarray,
    w2c_rev: np.ndarray,
    depth_median_fwd: np.ndarray | None = None,
    depth_median_rev: np.ndarray | None = None,
    min_baseline_rel: float = 0.03,
) -> tuple[dict, dict]:
    """Group and per-view order-stability scores from the poses of the two passes.

    Args:
        w2c_fwd: (S, 4, 4) poses of the pass in the given order.
        w2c_rev: (S, 4, 4) poses of the reversed pass, **already put back into the given
            order** (``pred_rev.w2c[::-1]``).
        depth_median_fwd, depth_median_rev: (S,) median predicted depth of each view in
            each pass (same view order as the poses), for the baseline limit.

    Returns:
        (group dict with the :data:`STAB_DIRECTIONS` columns and ``stab_n_pairs_trans``,
        per-view dict with ``stab_pose``: the median disagreement of the view's pairs)
    """
    sa = depth_scale(depth_median_fwd) if depth_median_fwd is not None else float("nan")
    sb = depth_scale(depth_median_rev) if depth_median_rev is not None else float("nan")
    d = pair_disagreement(w2c_fwd, w2c_rev, sa, sb, min_baseline_rel=min_baseline_rel)
    pairs, pose = d["pairs"], d["pose"]
    S = len(w2c_fwd)
    view = np.full(S, np.nan)
    for v in range(S):
        view[v] = _nan(np.median, pose[(pairs[:, 0] == v) | (pairs[:, 1] == v)])
    finite = pose[np.isfinite(pose)]
    agree30 = float(np.mean([(finite < t).mean() for t in range(1, 31)])) if finite.size else float("nan")
    group = {
        "stab_pose_median": _nan(np.median, pose),
        "stab_pose_mean": _nan(np.mean, pose),
        "stab_rot_median": _nan(np.median, d["rot"]),
        "stab_rot_mean": _nan(np.mean, d["rot"]),
        "stab_trans_median": _nan(np.median, d["trans"]),
        "stab_trans_mean": _nan(np.mean, d["trans"]),
        "stab_agree30": agree30,
        "stab_view_max": _nan(np.max, view),
        "stab_baseline_logratio": _nan(np.median, d["baseline_logratio"]),
        "stab_n_pairs_trans": int(np.isfinite(d["trans"]).sum()),
    }
    return group, {"stab_pose": view}


__all__ = ["STAB_DIRECTIONS", "reverse_group", "depth_scale", "pair_disagreement", "order_disagreement"]
