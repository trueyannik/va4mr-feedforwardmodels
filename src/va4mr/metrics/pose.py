"""Camera pose metrics for a group of views.

Feed-forward models predict poses only up to a similarity transform (gauge + scale),
so the primary metrics are *relative* and scale-invariant:

- RRE: angle of ``R_pred_ij^T R_gt_ij`` for every pair (i < j).
- RTE: angle between predicted and ground-truth relative translation directions.
  Signs are not folded (a reversed direction is 180°, i.e. a failure). Pairs whose
  ground-truth baseline is below ``min_baseline`` metres (default 5 cm) are skipped
  (NaN): their direction is dominated by noise. WP1 used 2 cm; pairs 2-5 cm apart
  still had 30-60° RTE in good reconstructions.
- AUC@τ: area under the accuracy curve of ``max(RRE, RTE)`` for thresholds 1..τ
  degrees, as in the VGGT paper.

Secondary: ATE RMSE (metres) of camera centres after Sim(3) Umeyama alignment.
"""

from __future__ import annotations

import numpy as np

from ..geometry import angle_between_deg, apply_sim3, invert_se3, rotation_angle_deg, umeyama


def relative_poses(w2c: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """``T_ij = w2c_j @ c2w_i`` (maps camera-i coordinates to camera j) for each pair."""
    c2w = invert_se3(w2c)
    return w2c[pairs[:, 1]] @ c2w[pairs[:, 0]]


def all_pairs(n: int) -> np.ndarray:
    i, j = np.triu_indices(n, k=1)
    return np.stack([i, j], axis=1)


def pairwise_errors(
    pred_w2c: np.ndarray, gt_w2c: np.ndarray, min_baseline: float = 0.05
) -> dict[str, np.ndarray]:
    """Per-pair rotation/translation errors. Returns arrays over pairs (i < j)."""
    pred_w2c = np.asarray(pred_w2c, dtype=np.float64)
    gt_w2c = np.asarray(gt_w2c, dtype=np.float64)
    pairs = all_pairs(len(gt_w2c))
    Tp = relative_poses(pred_w2c, pairs)
    Tg = relative_poses(gt_w2c, pairs)
    rre = rotation_angle_deg(np.swapaxes(Tp[:, :3, :3], -1, -2) @ Tg[:, :3, :3])
    # direction of camera i's centre seen from camera j; equivalent to the translation of T_ij
    tp, tg = Tp[:, :3, 3], Tg[:, :3, 3]
    baseline = np.linalg.norm(tg, axis=-1)
    rte = angle_between_deg(tp, tg)
    rte = np.where(baseline >= min_baseline, rte, np.nan)
    return {"pairs": pairs, "rre": rre, "rte": rte, "baseline": baseline}


def auc(errors_deg: np.ndarray, max_threshold: int) -> float:
    """Mean accuracy over thresholds 1..max_threshold degrees (NaN errors are ignored)."""
    e = np.asarray(errors_deg, dtype=np.float64)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return float("nan")
    thresholds = np.arange(1, max_threshold + 1)
    return float(np.mean([(e < t).mean() for t in thresholds]))


def ate_rmse(pred_c2w: np.ndarray, gt_c2w: np.ndarray) -> tuple[float, tuple[float, np.ndarray, np.ndarray]]:
    """RMSE of camera centres after Sim(3) alignment of predicted to GT centres (metres)."""
    pc = np.asarray(pred_c2w)[:, :3, 3]
    gc = np.asarray(gt_c2w)[:, :3, 3]
    s, R, t = umeyama(pc, gc, with_scale=True)
    err = np.linalg.norm(apply_sim3(pc, s, R, t) - gc, axis=-1)
    return float(np.sqrt(np.mean(err**2))), (s, R, t)


def per_view_errors(pair_err: dict[str, np.ndarray], n_views: int) -> dict[str, np.ndarray]:
    """Mean / max RRE and RTE over all pairs that involve each view."""
    pairs = pair_err["pairs"]
    out = {k: np.full(n_views, np.nan) for k in ("rre_mean", "rre_max", "rte_mean", "rte_max")}
    for v in range(n_views):
        m = (pairs[:, 0] == v) | (pairs[:, 1] == v)
        for name in ("rre", "rte"):
            e = pair_err[name][m]
            e = e[np.isfinite(e)]
            if e.size:
                out[f"{name}_mean"][v] = e.mean()
                out[f"{name}_max"][v] = e.max()
    return out


def pose_metrics(
    pred_w2c: np.ndarray,
    gt_c2w: np.ndarray,
    min_baseline: float = 0.05,
    auc_thresholds: tuple[int, ...] = (5, 15, 30),
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Group-level summary and per-view errors.

    Args:
        pred_w2c: (S, 4, 4) predicted world-to-camera poses (any gauge / scale).
        gt_c2w: (S, 4, 4) ground-truth camera-to-world poses.

    Returns:
        (summary dict of floats, per-view dict of (S,) arrays)
    """
    gt_w2c = invert_se3(gt_c2w)
    pe = pairwise_errors(pred_w2c, gt_w2c, min_baseline=min_baseline)
    rre, rte = pe["rre"], pe["rte"]
    combined = np.fmax(rre, rte)  # ignores NaN RTE of short-baseline pairs
    n = len(gt_c2w)
    summary: dict[str, float] = {
        "n_views": n,
        "n_pairs": len(rre),
        "n_pairs_rte": int(np.isfinite(rte).sum()),
        "rre_mean": float(np.mean(rre)),
        "rre_median": float(np.median(rre)),
        "rre_max": float(np.max(rre)),
        "rte_mean": float(np.nanmean(rte)) if np.isfinite(rte).any() else float("nan"),
        "rte_median": float(np.nanmedian(rte)) if np.isfinite(rte).any() else float("nan"),
        "rte_max": float(np.nanmax(rte)) if np.isfinite(rte).any() else float("nan"),
    }
    for tau in auc_thresholds:
        summary[f"auc{tau}"] = auc(combined, tau)
    if n >= 3:
        summary["ate_rmse"], _ = ate_rmse(invert_se3(pred_w2c), gt_c2w)
    else:
        summary["ate_rmse"] = float("nan")
    return summary, per_view_errors(pe, n)
