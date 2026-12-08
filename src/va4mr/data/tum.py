"""TUM RGB-D benchmark loader.

Dataset layout (one folder per sequence, as extracted from the official .tgz)::

    data/tum_rgbd/rgbd_dataset_freiburg1_xyz/
        rgb/  depth/  rgb.txt  depth.txt  groundtruth.txt

Notes on the data (https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats):

- ``groundtruth.txt``: ``timestamp tx ty tz qx qy qz qw``, the pose of the colour
  camera's optical centre in the motion-capture world, i.e. camera-to-world.
- Depth PNGs are 16 bit, scaled by 5000 (5000 = 1 m), 0 = no measurement. They are
  already registered to the colour image's pixel grid.
- Depth images are already corrected for the Kinect's depth scale error by TUM.
- fr1/fr2 colour images are distorted. Two intrinsics modes:

  * ``undistort=False`` (default): raw images with the ROS default intrinsics
    (fx = fy = 525, cx = 319.5, cy = 239.5). This is what TUM recommends, because the
    depth was registered by the OpenNI driver and undistorting it "is not trivial".
  * ``undistort=True``: RGB and depth are remapped with the same undistortion map
    (depth: nearest neighbour), so both fit a pinhole camera with the calibrated K.

  GPU session 1 (WP1 baseline) compared both with VGGT: raw gave lower depth error in
  125 of 131 fr1/fr2 groups and lower 3D error in 124, so raw is the default.
  fr3 images are already undistorted, so both modes use the fr3 calibration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

DEPTH_FACTOR = 5000.0
DEFAULT_DATA_ROOT = Path("data/tum_rgbd")


@dataclass(frozen=True)
class CameraCalib:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, float, float, float, float]  # OpenCV order: k1 k2 p1 p2 k3
    width: int = 640
    height: int = 480

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def is_distorted(self) -> bool:
        return any(abs(d) > 0 for d in self.dist)


# TUM's recommended intrinsics for raw (not undistorted) fr1/fr2 images.
ROS_DEFAULT = CameraCalib(525.0, 525.0, 319.5, 239.5, (0.0, 0.0, 0.0, 0.0, 0.0))

# Official calibration of the colour cameras.
CALIBRATION: dict[str, CameraCalib] = {
    "freiburg1": CameraCalib(517.3, 516.5, 318.6, 255.3, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    "freiburg2": CameraCalib(520.9, 521.0, 325.1, 249.7, (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
    "freiburg3": CameraCalib(535.4, 539.2, 320.1, 247.6, (0.0, 0.0, 0.0, 0.0, 0.0)),
}


def resolve_sequence_dir(name: str | Path, data_root: str | Path = DEFAULT_DATA_ROOT) -> Path:
    """Accept a path, a full folder name, or a short alias like ``fr1_xyz``."""
    p = Path(name)
    if p.is_dir():
        return p
    data_root = Path(data_root)
    m = re.fullmatch(r"fr([123])_(.+)", str(name))
    candidates = [data_root / str(name)]
    if m:
        candidates.append(data_root / f"rgbd_dataset_freiburg{m.group(1)}_{m.group(2)}")
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(f"sequence {name!r} not found (tried {[str(c) for c in candidates]})")


def short_name(seq_dir: Path) -> str:
    """``rgbd_dataset_freiburg1_xyz`` -> ``fr1_xyz``."""
    m = re.search(r"freiburg([123])_(.+)$", seq_dir.name)
    return f"fr{m.group(1)}_{m.group(2)}" if m else seq_dir.name


def camera_of(seq_dir: Path) -> str:
    m = re.search(r"freiburg([123])", seq_dir.name)
    if not m:
        raise ValueError(f"cannot infer camera (freiburg1/2/3) from folder name {seq_dir.name!r}")
    return f"freiburg{m.group(1)}"


def read_file_list(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read ``rgb.txt`` / ``depth.txt``: returns timestamps and relative file paths."""
    stamps, files = [], []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ts, rel = line.split()[:2]
        stamps.append(float(ts))
        files.append(rel)
    return np.asarray(stamps), files


def read_groundtruth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ``groundtruth.txt``: timestamps (N,), translations (N, 3), quaternions xyzw (N, 4)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals = [float(x) for x in line.split()]
        if len(vals) != 8 or not all(np.isfinite(vals)):
            continue  # a few TUM files contain NaN rows
        rows.append(vals)
    a = np.asarray(rows)
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def associate(stamps_a: np.ndarray, stamps_b: np.ndarray, max_dt: float = 0.02) -> list[tuple[int, int]]:
    """One-to-one timestamp matching like TUM's ``associate.py`` (greedy by smallest gap).

    Returns index pairs ``(i, j)`` sorted by ``i``.
    """
    stamps_a = np.asarray(stamps_a)
    stamps_b = np.asarray(stamps_b)
    order_b = np.argsort(stamps_b)
    sb = stamps_b[order_b]
    cand = []
    for i, ta in enumerate(stamps_a):
        k = np.searchsorted(sb, ta)
        for kk in range(max(k - 2, 0), min(k + 2, len(sb))):
            dt = abs(sb[kk] - ta)
            if dt < max_dt:
                cand.append((dt, i, int(order_b[kk])))
    cand.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    pairs.sort()
    return pairs


def interpolate_poses(
    gt_stamps: np.ndarray,
    gt_t: np.ndarray,
    gt_q: np.ndarray,
    query: np.ndarray,
    max_gap: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate camera-to-world poses at ``query`` timestamps.

    Translation is interpolated linearly, rotation with slerp. A query is invalid if it
    lies outside the ground-truth time range or the bracketing samples are more than
    ``max_gap`` seconds apart (motion-capture dropouts).

    Returns:
        poses (M, 4, 4) c2w (identity where invalid) and a validity mask (M,).
    """
    query = np.asarray(query, dtype=np.float64)
    order = np.argsort(gt_stamps)
    ts, t, q = gt_stamps[order], gt_t[order], gt_q[order]
    n = len(ts)
    k = np.searchsorted(ts, query, side="right")  # ts[k-1] <= query < ts[k]
    a = np.clip(k - 1, 0, n - 1)
    b = np.clip(k, 0, n - 1)
    on_sample = ts[a] == query
    gap = ts[b] - ts[a]
    valid = (k >= 1) & ((k < n) | on_sample) & ((gap <= max_gap) | on_sample)

    alpha = np.where(gap > 0, (query - ts[a]) / np.where(gap > 0, gap, 1.0), 0.0)
    alpha = np.where(valid, np.clip(alpha, 0.0, 1.0), 0.0)

    rots = Rotation.from_quat(q)
    rel = (rots[a].inv() * rots[b]).as_rotvec()  # slerp: R_a * exp(alpha * log(R_a^-1 R_b))
    R = rots[a] * Rotation.from_rotvec(alpha[:, None] * rel)

    poses = np.tile(np.eye(4), (len(query), 1, 1))
    poses[:, :3, :3] = R.as_matrix()
    poses[:, :3, 3] = (1 - alpha)[:, None] * t[a] + alpha[:, None] * t[b]
    poses[~valid] = np.eye(4)
    return poses, valid


@dataclass(frozen=True)
class TumFrame:
    timestamp: float  # RGB timestamp (frame identifier)
    rgb_path: Path
    depth_path: Path
    depth_timestamp: float
    c2w: np.ndarray  # (4, 4), ground truth interpolated at the RGB timestamp


class TumSequence:
    """A TUM RGB-D sequence with associated RGB, depth and ground-truth pose per frame.

    Only frames that have a matching depth image and a valid ground-truth pose are kept.
    """

    def __init__(
        self,
        name_or_path: str | Path,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        undistort: bool = False,
        max_dt: float = 0.02,
        max_gt_gap: float = 0.05,
        camera: str | None = None,
    ):
        self.root = resolve_sequence_dir(name_or_path, data_root)
        self.name = short_name(self.root)
        self.camera = camera or camera_of(self.root)
        self.calib = CALIBRATION[self.camera]
        self.undistort = undistort and self.calib.is_distorted
        # pinhole intrinsics matching the images this loader returns
        self._K = ROS_DEFAULT.K if (self.calib.is_distorted and not undistort) else self.calib.K

        rgb_ts, rgb_files = read_file_list(self.root / "rgb.txt")
        depth_ts, depth_files = read_file_list(self.root / "depth.txt")
        gt_ts, gt_t, gt_q = read_groundtruth(self.root / "groundtruth.txt")

        pairs = associate(rgb_ts, depth_ts, max_dt=max_dt)
        ia = np.array([p[0] for p in pairs], dtype=int)
        ib = np.array([p[1] for p in pairs], dtype=int)
        poses, valid = interpolate_poses(gt_ts, gt_t, gt_q, rgb_ts[ia], max_gap=max_gt_gap)

        self.frames: list[TumFrame] = [
            TumFrame(
                timestamp=float(rgb_ts[a]),
                rgb_path=self.root / rgb_files[a],
                depth_path=self.root / depth_files[b],
                depth_timestamp=float(depth_ts[b]),
                c2w=poses[m],
            )
            for m, (a, b) in enumerate(zip(ia, ib))
            if valid[m]
        ]
        self._index = {round(f.timestamp, 6): i for i, f in enumerate(self.frames)}

    def __len__(self) -> int:
        return len(self.frames)

    def __repr__(self) -> str:
        return f"TumSequence({self.name!r}, frames={len(self)}, camera={self.camera}, undistort={self.undistort})"

    @property
    def K(self) -> np.ndarray:
        """Pinhole intrinsics of the images returned by :meth:`load_rgb` / :meth:`load_depth`."""
        return self._K.copy()

    @property
    def timestamps(self) -> np.ndarray:
        return np.array([f.timestamp for f in self.frames])

    @property
    def c2w(self) -> np.ndarray:
        return np.stack([f.c2w for f in self.frames])

    def index_of(self, timestamp: float) -> int:
        return self._index[round(float(timestamp), 6)]

    @cached_property
    def _undistort_maps(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.calib
        return cv2.initUndistortRectifyMap(
            c.K, np.asarray(c.dist), None, c.K, (c.width, c.height), cv2.CV_32FC1
        )

    def load_rgb(self, i: int) -> np.ndarray:
        """uint8 RGB image (H, W, 3)."""
        img = np.asarray(Image.open(self.frames[i].rgb_path).convert("RGB"))
        if self.undistort:
            mx, my = self._undistort_maps
            img = cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return img

    def load_depth(self, i: int) -> np.ndarray:
        """float32 depth in metres (H, W); 0 = invalid."""
        raw = np.asarray(Image.open(self.frames[i].depth_path))
        depth = raw.astype(np.float32) / DEPTH_FACTOR
        if self.undistort:
            mx, my = self._undistort_maps
            depth = cv2.remap(depth, mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return depth
