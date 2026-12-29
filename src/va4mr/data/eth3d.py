"""ETH3D SLAM benchmark loader (https://www.eth3d.net/slam_overview).

The dataset uses the TUM RGB-D folder layout, so :class:`TumSequence` does most of the
work. Each sequence comes as two archives that unpack into the same folder:
``<name>_mono.zip`` (images, poses, calibration) and ``<name>_rgbd.zip`` (depth)::

    data/eth3d_slam/sfm_garden/
        rgb/  depth/  rgb.txt  depth.txt  groundtruth.txt  calibration.txt

Differences to TUM that are handled here (docs/eth3d.md explains and justifies them):

- **Intrinsics** are read from ``calibration.txt`` (fx fy cx cy). The images are already
  undistorted.
- **Image size:** 739x458 indoors, 743x465 for the ``sfm_*`` sequences. All images and
  depth maps are cropped to 739x458 around the centre, because a group and its distractor
  must have the same size. The principal point is moved accordingly; no resampling.
- **Poses:** the indoor sequences have motion-capture poses at 100 Hz, which are
  interpolated exactly like on TUM. The ``sfm_*`` sequences have one Structure-from-Motion
  pose per registered image. There, an image keeps its own pose and is dropped if it has
  none; poses are never interpolated between images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .tum import (
    CameraCalib,
    TumFrame,
    TumSequence,
    associate,
    interpolate_poses,
    read_file_list,
    read_groundtruth,
)

WIDTH, HEIGHT = 739, 458
OWN_POSE_DT = 1e-3  # s; image and pose time stamps of one image differ by about 0.02 ms


def is_eth3d(folder: Path) -> bool:
    """ETH3D folders contain a ``calibration.txt``, TUM folders do not."""
    return (folder / "calibration.txt").is_file()


class Eth3dSequence(TumSequence):
    """An ETH3D SLAM sequence with the interface of :class:`TumSequence`."""

    def __init__(self, folder: str | Path, max_dt: float = 0.02, max_gt_gap: float = 0.05, undistort: bool = False):
        self.root = Path(folder)
        self.name = self.root.name
        self.camera = "eth3d"
        self.undistort = False  # images are undistorted already

        rgb_ts, rgb_files = read_file_list(self.root / "rgb.txt")
        depth_ts, depth_files = read_file_list(self.root / "depth.txt")
        gt_ts, gt_t, gt_q = read_groundtruth(self.root / "groundtruth.txt")

        with Image.open(self.root / rgb_files[0]) as im:
            w, h = im.size
        if w < WIDTH or h < HEIGHT:
            raise ValueError(f"{self.name}: images are {w}x{h}, smaller than {WIDTH}x{HEIGHT}")
        self._x0, self._y0 = (w - WIDTH) // 2, (h - HEIGHT) // 2
        fx, fy, cx, cy = map(float, (self.root / "calibration.txt").read_text().split()[:4])
        self.calib = CameraCalib(fx, fy, cx - self._x0, cy - self._y0, (0.0,) * 5, WIDTH, HEIGHT)
        self._K = self.calib.K

        pairs = associate(rgb_ts, depth_ts, max_dt=max_dt)
        ia = np.array([p[0] for p in pairs], dtype=int)
        ib = np.array([p[1] for p in pairs], dtype=int)
        self.pose_per_image = bool(np.median(np.diff(gt_ts)) > max_gt_gap)
        if self.pose_per_image:
            order = np.argsort(gt_ts)
            ts = gt_ts[order]
            k = np.clip(np.searchsorted(ts, rgb_ts[ia]), 1, len(ts) - 1)
            k -= rgb_ts[ia] - ts[k - 1] < ts[k] - rgb_ts[ia]  # nearest pose
            valid = np.abs(ts[k] - rgb_ts[ia]) <= OWN_POSE_DT
            poses, _ = interpolate_poses(ts, gt_t[order], gt_q[order], ts[k])
        else:
            poses, valid = interpolate_poses(gt_ts, gt_t, gt_q, rgb_ts[ia], max_gap=max_gt_gap)

        self.frames = [
            TumFrame(float(rgb_ts[a]), self.root / rgb_files[a], self.root / depth_files[b], float(depth_ts[b]), poses[m])
            for m, (a, b) in enumerate(zip(ia, ib))
            if valid[m]
        ]
        self._index = {round(f.timestamp, 6): i for i, f in enumerate(self.frames)}

    def _crop(self, a: np.ndarray) -> np.ndarray:
        return a[self._y0 : self._y0 + HEIGHT, self._x0 : self._x0 + WIDTH]

    def load_rgb(self, i: int) -> np.ndarray:
        return self._crop(super().load_rgb(i))

    def load_depth(self, i: int) -> np.ndarray:
        return self._crop(super().load_depth(i))
