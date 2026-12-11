"""Synthetic fixtures: no dataset or GPU needed."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from va4mr.data.groups import GroupData, GroupSpec

K_TUM = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]])


def plane_depth(K: np.ndarray, c2w: np.ndarray, H: int, W: int, plane_z: float = 3.0) -> np.ndarray:
    """Depth of the world plane z = plane_z seen by a camera (0 where not hit)."""
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], -1)
    dirs_w = rays @ c2w[:3, :3].T
    lam = (plane_z - c2w[2, 3]) / dirs_w[..., 2]
    return np.where(lam > 0, lam, 0.0).astype(np.float32)  # ray z-component in camera = 1 -> depth = lam


def make_plane_group(n: int = 4, H: int = 480, W: int = 640, seed: int = 0, group_id: str = "synthetic") -> GroupData:
    """Cameras moving sideways in front of a wall, slightly rotating."""
    rng = np.random.default_rng(seed)
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        c2w[i, :3, :3] = Rotation.from_euler("xyz", [0.02 * i, 0.05 * i, 0.01 * i]).as_matrix()
        c2w[i, :3, 3] = [0.15 * i, 0.03 * i, 0.05 * i]
    depth = np.stack([plane_depth(K_TUM, c2w[i], H, W) for i in range(n)])
    depth[:, :20, :20] = 0.0  # a hole, like missing Kinect depth
    images = [rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8) for _ in range(n)]
    spec = GroupSpec(group_id=group_id, sequence="synthetic", timestamps=[float(i) for i in range(n)])
    return GroupData(spec, images, depth, np.repeat(K_TUM[None], n, 0), c2w, np.ones(n, dtype=bool))


@pytest.fixture
def plane_group() -> GroupData:
    return make_plane_group()


def write_fake_sequence(root, n: int = 6, seed: int = 0, depth_m: float = 2.0):
    """Write a tiny TUM-format sequence folder at ``root`` (use fr3 naming: no undistortion).

    Ground truth moves along x at 1 m/s and rotates about z at 1 rad/s; frames are 1/30 s apart.
    """
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    rgb_ts = 100.0 + np.arange(n) / 30.0
    depth_ts = rgb_ts + 0.004  # slightly offset, like the real data
    rgb_lines = ["# color images", "# file: fake", "# timestamp filename"]
    depth_lines = ["# depth maps", "# file: fake", "# timestamp filename"]
    rng = np.random.default_rng(seed)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)).save(root / f"rgb/{rgb_ts[i]:.6f}.png")
        d = np.full((480, 640), depth_m * 5000, dtype=np.uint16)
        d[0, 0] = 0
        Image.fromarray(d).save(root / f"depth/{depth_ts[i]:.6f}.png")
        rgb_lines.append(f"{rgb_ts[i]:.6f} rgb/{rgb_ts[i]:.6f}.png")
        depth_lines.append(f"{depth_ts[i]:.6f} depth/{depth_ts[i]:.6f}.png")
    gt_lines = ["# ground truth trajectory", "# file: fake", "# timestamp tx ty tz qx qy qz qw"]
    for ts in np.arange(99.9, 100.0 + n / 30.0 + 0.1, 0.01):
        q = Rotation.from_rotvec([0, 0, ts - 100.0]).as_quat()
        gt_lines.append(f"{ts:.4f} {ts - 100.0:.6f} 0 0 {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}")
    (root / "rgb.txt").write_text("\n".join(rgb_lines) + "\n")
    (root / "depth.txt").write_text("\n".join(depth_lines) + "\n")
    (root / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n")
    return root


@pytest.fixture
def fake_tum(tmp_path):
    """A tiny TUM-format sequence folder (fr3 naming, so no undistortion)."""
    return write_fake_sequence(tmp_path / "tum_rgbd" / "rgbd_dataset_freiburg3_fake")


@pytest.fixture
def fake_tum_pair(tmp_path):
    """Two fake sequences in one data root: ``fr3_fake`` (12 frames) and an unrelated ``fr3_other``."""
    root = tmp_path / "tum_rgbd"
    a = write_fake_sequence(root / "rgbd_dataset_freiburg3_fake", n=12, seed=0)
    b = write_fake_sequence(root / "rgbd_dataset_freiburg3_other", n=6, seed=1, depth_m=3.0)
    return a, b
