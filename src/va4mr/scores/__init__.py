"""WP3 training-free reliability scores.

:func:`compute_scores` runs every score on one prediction and its input images. Scores
see only what a user of the model would have: the prediction and the images, never
the ground truth or which view is a distractor.

Columns keep their natural meaning (a confidence, an agreement fraction, an angle).
:data:`DIRECTIONS` gives the orientation: ``+1`` if higher means more reliable, ``-1``
if lower does. WP4 multiplies by it before ranking.
"""

from __future__ import annotations

import numpy as np

from ..models.base import Prediction
from .image_scores import image_scores
from .model_scores import confidence_scores, depth_point_scores, multiview_scores

# group-level columns -> +1 (higher = more reliable) or -1 (lower = more reliable)
GROUP_DIRECTIONS: dict[str, int] = {
    **{f"{h}_{s}": +1 for h in ("dconf", "pconf") for s in ("mean", "median", "q10", "view_min")},
    "dp_err_median": -1,
    "dp_agree": +1,
    "dp_agree_view_min": +1,
    "mv_agree": +1,
    "mv_agree_view_min": +1,
    "mv_support_min": +1,
    "mv_overlap_mean": +1,
    "epi_inlier": +1,
    "epi_inlier_view_min": +1,
    "epi_inlier_1px": +1,
    "epi_inlier_10px": +1,
    "epi_pairs_frac": +1,
    "epi_sampson": -1,
    "ref_rot_err": -1,
    "ref_trans_err": -1,
    "ref_rot_err_view_max": -1,
    "ref5_rot_err": -1,
    "ref5_trans_err": -1,
    "in_matches_min": +1,
    "in_matches_mean": +1,
    "in_sharpness_min": +1,
}
VIEW_DIRECTIONS: dict[str, int] = {
    **{f"{h}_{s}": +1 for h in ("dconf", "pconf") for s in ("mean", "median", "q10")},
    "dp_err_median": -1,
    "dp_agree": +1,
    "mv_agree": +1,
    "mv_support": +1,
    "epi_inlier": +1,
    "epi_sampson": -1,
    "ref_rot_err": -1,
    "ref_trans_err": -1,
    "ref5_rot_err": -1,
    "ref5_trans_err": -1,
    "in_matches": +1,
    "in_sharpness": +1,
}
# scores that look only at the images (baselines to beat)
INPUT_ONLY = {"in_matches_min", "in_matches_mean", "in_sharpness_min", "in_matches", "in_sharpness"}


def compute_scores(
    pred: Prediction, images: list[np.ndarray] | None = None, **image_kwargs
) -> tuple[dict, list[dict]]:
    """All scores for one group.

    Args:
        pred: the model's prediction.
        images: the uint8 RGB images the model saw (original resolution). Without them,
            only the scores from the model output are computed.
        image_kwargs: passed to :func:`image_scores` (``thr_px``, ``min_matches``, ...).

    Returns:
        (group row, list of per-view rows with a ``view`` index)
    """
    parts = [confidence_scores(pred), depth_point_scores(pred), multiview_scores(pred)]
    if images is not None:
        parts.append(image_scores(pred, images, **image_kwargs))
    group: dict = {}
    per_view: dict = {}
    for g, v in parts:
        group.update(g)
        per_view.update(v)
    views = [{"view": k, **{name: float(arr[k]) for name, arr in per_view.items()}} for k in range(pred.size)]
    return group, views


__all__ = ["GROUP_DIRECTIONS", "VIEW_DIRECTIONS", "INPUT_ONLY", "compute_scores"]
