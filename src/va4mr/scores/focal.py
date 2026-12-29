"""Focal length spread: do all images of a group get the same focal length?

The images of one scene come from one camera with a fixed focal length, so the predicted
focal lengths should be equal. The score needs neither feature matches nor the calibration.

1. Leave out the image whose focal length is furthest from the median of the group. A single
   distractor that does not disturb the reconstruction should only change its own focal
   length. A distractor that does disturb it should change the others as well, and this
   remains visible. The rule covers one distractor per group.
2. Score = coefficient of variation of the others (standard deviation / mean).
   Lower means more reliable.
"""

from __future__ import annotations

import numpy as np


def focal_lengths(K: np.ndarray) -> np.ndarray:
    """Mean of fx and fy per view, from intrinsics (S, 3, 3)."""
    return (K[:, 0, 0] + K[:, 1, 1]) / 2


def without_most_deviating(f: np.ndarray) -> np.ndarray:
    """``f`` without the value that is furthest from the median."""
    f = np.asarray(f, dtype=float)
    return np.delete(f, np.argmax(np.abs(f - np.median(f))))


def coefficient_of_variation(f: np.ndarray) -> float:
    f = np.asarray(f, dtype=float)
    return float(np.std(f) / np.mean(f))


def focal_spread(K: np.ndarray) -> float:
    """The score of one group, from its predicted intrinsics (S, 3, 3)."""
    return coefficient_of_variation(without_most_deviating(focal_lengths(K)))
