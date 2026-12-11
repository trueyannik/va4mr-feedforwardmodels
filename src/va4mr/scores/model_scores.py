"""Reliability scores from the model's own output (no images, no ground truth).

- **Confidence:** statistics of the log-confidence of the depth and point heads.
- **Depth vs. point map:** VGGT predicts depth (with cameras) and world points with
  separate heads. Unprojecting the depth with the predicted cameras should give the
  point map; disagreement means the heads tell different stories.
- **Multi-view consistency:** view i's predicted depth, moved into view j with the
  predicted poses, should agree with view j's predicted depth where they overlap.

Every function returns ``(group dict, per-view dict of (S,) arrays)``. The values keep
their natural meaning (an error is an error); :data:`va4mr.scores.DIRECTIONS` says
whether higher means more reliable.
"""

from __future__ import annotations

import numpy as np

from ..geometry import covisibility
from ..models.base import Prediction


def confidence_scores(pred: Prediction) -> tuple[dict, dict]:
    """Mean, median and 10% quantile of log-confidence, per view and over the group.

    ``*_view_min`` is the lowest per-view mean: the least confident view of the group.
    """
    g, v = {}, {}
    for name, conf in (("dconf", pred.depth_conf), ("pconf", pred.points_conf)):
        if conf is None:
            continue
        lc = np.log(np.clip(np.asarray(conf, dtype=np.float64), 1e-6, None)).reshape(pred.size, -1)
        v[f"{name}_mean"] = lc.mean(axis=1)
        v[f"{name}_median"] = np.median(lc, axis=1)
        v[f"{name}_q10"] = np.quantile(lc, 0.1, axis=1)
        g[f"{name}_mean"] = float(lc.mean())
        g[f"{name}_median"] = float(np.median(lc))
        g[f"{name}_q10"] = float(np.quantile(lc, 0.1))
        g[f"{name}_view_min"] = float(v[f"{name}_mean"].min())
    return g, v


def depth_point_scores(pred: Prediction, tol: float = 0.05) -> tuple[dict, dict]:
    """Agreement of the depth head (unprojected with the predicted cameras) and the point head.

    Per pixel: ``|p_depth - p_points| / depth``, i.e. relative to the distance from the
    camera, so the score does not depend on the prediction's arbitrary scale.

    Returns ``dp_err_median`` (median relative distance) and ``dp_agree`` (fraction of
    pixels closer than ``tol``) per view; over the group also the worst view.
    """
    if pred.points is None:
        return {}, {}
    depth = np.asarray(pred.depth, dtype=np.float64)
    err = np.linalg.norm(pred.depth_points() - np.asarray(pred.points, dtype=np.float64), axis=-1)
    valid = np.isfinite(err) & (depth > 0)
    rel = np.where(valid, err / np.where(valid, depth, 1.0), np.nan)
    v = {
        "dp_err_median": np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in rel]),
        "dp_agree": np.array([np.mean(r[np.isfinite(r)] < tol) if np.isfinite(r).any() else np.nan for r in rel]),
    }
    allr = rel[np.isfinite(rel)]
    g = {
        "dp_err_median": float(np.median(allr)) if allr.size else np.nan,
        "dp_agree": float(np.mean(allr < tol)) if allr.size else np.nan,
        "dp_agree_view_min": float(np.nanmin(v["dp_agree"])),
    }
    return g, v


def multiview_scores(
    pred: Prediction, rel_tol: float = 0.05, stride: int = 2, min_in_view: float = 0.05
) -> tuple[dict, dict]:
    """Cross-view agreement of the predicted depth maps under the predicted cameras.

    For every ordered pair (i, j), view i's depth is lifted to 3D, moved into camera j
    and projected (same code as the ground-truth covisibility). Among the pixels that
    land inside image j, ``agree[i, j]`` is the fraction whose depth matches view j's
    prediction within ``rel_tol``. Pairs whose predicted overlap is below
    ``min_in_view`` say nothing about consistency and are skipped.

    Per view:
        ``mv_agree``: agreement over the view's pairs (both directions), weighted by how
        much of the view lands in the partner;
        ``mv_support``: the best partner's consistent overlap, ``max_j min(c_ij, c_ji)``
        with ``c = in_view * agree``. Low means no other view confirms this one.
    Group: weighted agreement over all pairs, the worst view's agreement and the worst
    view's support.
    """
    S = pred.size
    c2w, w2c = pred.c2w, pred.w2c
    depth = np.asarray(pred.depth, dtype=np.float64)
    in_view = np.full((S, S), np.nan)
    agree = np.full((S, S), np.nan)
    for i in range(S):
        for j in range(S):
            if i == j:
                continue
            r = covisibility(depth[i], pred.K[i], c2w[i], depth[j], pred.K[j], w2c[j], rel_tol=rel_tol, stride=stride)
            in_view[i, j] = r["in_view"]
            if r["in_view"] > 0 and np.isfinite(r["consistent"]):
                agree[i, j] = r["consistent"] / r["in_view"]
    usable = np.isfinite(agree) & (in_view >= min_in_view)
    w = np.where(usable, in_view, 0.0)
    a = np.where(usable, agree, 0.0)
    cons = np.where(np.isfinite(agree), in_view * agree, 0.0)
    sym = np.minimum(cons, cons.T)
    np.fill_diagonal(sym, np.nan)

    # each view: pairs where it is the source (rows) or the target (columns)
    w_view = w.sum(axis=1) + w.sum(axis=0)
    a_view = (w * a).sum(axis=1) + (w * a).sum(axis=0)
    mv_agree = np.where(w_view > 0, a_view / np.where(w_view > 0, w_view, 1.0), np.nan)
    v = {"mv_agree": mv_agree, "mv_support": np.nanmax(sym, axis=1)}
    g = {
        "mv_agree": float((w * a).sum() / w.sum()) if w.sum() > 0 else np.nan,
        "mv_agree_view_min": float(np.nanmin(mv_agree)) if np.isfinite(mv_agree).any() else np.nan,
        "mv_support_min": float(np.nanmin(v["mv_support"])),
        "mv_overlap_mean": float(np.nanmean(cons + np.where(np.eye(S, dtype=bool), np.nan, 0.0))),
    }
    return g, v
