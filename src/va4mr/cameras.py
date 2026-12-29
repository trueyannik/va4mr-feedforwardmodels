"""Predicted cameras of many groups in one small file.

Full predictions (depth and point maps, about 30 MB per group) are not kept in git. The
predicted poses and intrinsics are enough for every score that only looks at the cameras,
and take about 1 MB per model for all scenarios.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_cameras(path: str | Path, cameras: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Write ``{group_id: (w2c (S, 4, 4), K (S, 3, 3))}`` as one compressed ``.npz``."""
    names = sorted(cameras)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        group_id=np.array(names),
        n_views=np.array([len(cameras[n][0]) for n in names]),
        w2c=np.concatenate([cameras[n][0] for n in names]),
        K=np.concatenate([cameras[n][1] for n in names]),
    )


def load_cameras(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read a file written by :func:`save_cameras`."""
    with np.load(path) as z:
        ends = np.cumsum(z["n_views"])[:-1]
        return dict(zip(z["group_id"].tolist(), zip(np.split(z["w2c"], ends), np.split(z["K"], ends))))


def cameras_of(cameras: dict, group_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Cameras of a group. The undisturbed controls of WP2 repeat a clean group and share its cameras."""
    if group_id not in cameras:
        group_id = group_id.removesuffix("__blur_clean").removesuffix("__distr_clean")
    return cameras[group_id]
