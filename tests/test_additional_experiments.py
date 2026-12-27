"""Checks of the additional experiments (docs/additional_experiments.md) against known answers."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from va4mr.cameras import cameras_of, load_cameras, save_cameras
from va4mr.scores.focal import focal_spread

from .conftest import K_TUM, plane_depth

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "report")]


def intrinsics(*focal: float) -> np.ndarray:
    K = np.tile(np.eye(3), (len(focal), 1, 1))
    K[:, 0, 0] = K[:, 1, 1] = focal
    return K


# -- focal length spread --


def test_focal_spread_ignores_one_deviating_image():
    assert focal_spread(intrinsics(500, 500, 500, 500)) == 0
    assert focal_spread(intrinsics(500, 700, 500, 500)) == 0  # a distractor that changes only itself


def test_focal_spread_known_value_and_scale():
    f = np.array([490.0, 510.0, 490.0, 510.0, 900.0])  # without 900: mean 500, standard deviation 10
    assert focal_spread(intrinsics(*f)) == pytest.approx(0.02)
    assert focal_spread(intrinsics(*(3 * f))) == pytest.approx(0.02)  # a common factor does not matter


# -- saved cameras --


def test_cameras_round_trip_and_controls(tmp_path):
    rng = np.random.default_rng(0)
    cameras = {name: (rng.normal(size=(n, 4, 4)), rng.normal(size=(n, 3, 3))) for name, n in (("b", 9), ("a", 8))}
    save_cameras(tmp_path / "cameras.npz", cameras)
    loaded = load_cameras(tmp_path / "cameras.npz")
    assert set(loaded) == {"a", "b"}
    for name, (w2c, K) in cameras.items():
        np.testing.assert_array_equal(loaded[name][0], w2c)
        np.testing.assert_array_equal(loaded[name][1], K)
    np.testing.assert_array_equal(cameras_of(loaded, "a__distr_clean")[0], cameras["a"][0])


# -- group size --


@pytest.mark.parametrize("frames_left", [78, 70])  # 70: the sequence ends with the last base image
def test_group_sizes_are_nested_and_cover_the_same_time(frames_left):
    from run_group_size import SHARED, frame_offsets

    offsets = {n: frame_offsets(n, frames_left) for n in (4, 8, 16, 32)}
    assert offsets[4] == [10 * k for k in SHARED]
    assert offsets[8] == [10 * k for k in range(8)]
    for n, o in offsets.items():
        assert len(set(o)) == n and o == sorted(o) and o[-1] <= frames_left
    assert set(offsets[4]) < set(offsets[8]) < set(offsets[16]) < set(offsets[32])
    assert [o[-1] - o[0] for o in offsets.values()] == [70, 70, 75, 78]


# -- natural blur --


def test_blur_length_of_a_sideways_motion():
    from check_natural_blur import HALF_WINDOW, blur_length

    speed, distance, exposure = 0.3, 3.0, 1 / 30  # m/s, m, s
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = speed * HALF_WINDOW * np.array([-1, 0, 1])
    depth = plane_depth(K_TUM, poses[1], 480, 640, distance)
    expected = K_TUM[0, 0] * speed * exposure / distance  # f * v * t / z
    assert blur_length(depth, K_TUM, *poses, exposure) == pytest.approx(expected, rel=1e-3)
    assert blur_length(depth, K_TUM, poses[1], poses[1], poses[1], exposure) == pytest.approx(0, abs=1e-6)


# -- figures --


def test_alignment_for_the_figures():
    """A prediction that is only rotated, scaled and shifted is put exactly on the true cameras."""
    from fig_failure_cases import align

    rng = np.random.default_rng(0)
    gt = np.tile(np.eye(4), (6, 1, 1))
    gt[:, :3, :3], gt[:, :3, 3] = Rotation.random(6, random_state=0).as_matrix(), rng.normal(size=(6, 3))
    R0, s0, t0 = Rotation.from_euler("xyz", [0.4, -1.0, 2.0]).as_matrix(), 0.3, np.array([1.0, 2.0, 3.0])
    est = gt.copy()
    est[:, :3, :3], est[:, :3, 3] = R0 @ gt[:, :3, :3], s0 * gt[:, :3, 3] @ R0.T + t0
    s, R, t = align(est, gt)
    np.testing.assert_allclose(R @ est[:, :3, :3], gt[:, :3, :3], atol=1e-9)
    np.testing.assert_allclose(s * est[:, :3, 3] @ R.T + t, gt[:, :3, 3], atol=1e-9)
