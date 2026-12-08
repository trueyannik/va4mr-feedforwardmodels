import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from va4mr.data.groups import SequenceCache, fixed_stride_groups, load_group, read_manifest, write_manifest
from va4mr.data.tum import TumSequence, associate, interpolate_poses, resolve_sequence_dir


def test_associate_one_to_one():
    a = np.array([0.0, 0.033, 0.066, 0.5])
    b = np.array([0.005, 0.030, 0.07, 0.2])
    assert associate(a, b, max_dt=0.02) == [(0, 0), (1, 1), (2, 2)]


def test_interpolate_poses_midpoint_and_gaps():
    ts = np.array([0.0, 0.1, 1.0])
    t = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    q = Rotation.from_rotvec([[0, 0, 0], [0, 0, 0.2], [0, 0, 0.4]]).as_quat()
    poses, valid = interpolate_poses(ts, t, q, np.array([0.05, 0.1, 0.5, -1.0, 1.0, 2.0]), max_gap=0.2)
    assert valid.tolist() == [True, True, False, False, True, False]
    np.testing.assert_allclose(poses[0, :3, 3], [0.5, 0, 0])
    np.testing.assert_allclose(Rotation.from_matrix(poses[0, :3, :3]).as_rotvec(), [0, 0, 0.1], atol=1e-12)
    np.testing.assert_allclose(poses[1, :3, 3], [1.0, 0, 0])
    np.testing.assert_allclose(poses[4, :3, 3], [2.0, 0, 0])


def test_sequence_loading(fake_tum):
    seq = TumSequence(fake_tum.name, data_root=fake_tum.parent)
    assert seq.name == "fr3_fake" and seq.camera == "freiburg3" and not seq.undistort
    assert len(seq) == 6
    rgb = seq.load_rgb(0)
    depth = seq.load_depth(0)
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    assert depth.dtype == np.float32 and depth[0, 0] == 0.0 and depth[1, 1] == pytest.approx(2.0)
    # ground truth moves along x at 1 m/s: frame i at t = i / 30 s
    np.testing.assert_allclose(seq.c2w[:, 0, 3], np.arange(6) / 30.0, atol=1e-6)
    assert seq.index_of(seq.frames[3].timestamp) == 3
    assert resolve_sequence_dir("fr3_fake", fake_tum.parent) == fake_tum


def test_raw_mode_uses_ros_default_intrinsics(fake_tum):
    raw = TumSequence(fake_tum.name, data_root=fake_tum.parent, camera="freiburg1")  # raw is the default
    assert not raw.undistort
    np.testing.assert_allclose(raw.K, [[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])
    fr3 = TumSequence(fake_tum.name, data_root=fake_tum.parent, undistort=False)
    assert fr3.K[0, 0] == 535.4  # fr3 is already undistorted: keeps its calibration


def test_undistortion_keeps_shape(fake_tum):
    seq = TumSequence(fake_tum.name, data_root=fake_tum.parent, camera="freiburg1", undistort=True)
    assert seq.undistort
    assert seq.load_rgb(0).shape == (480, 640, 3)
    d = seq.load_depth(0)
    assert d.shape == (480, 640)
    assert set(np.unique(d)) <= {0.0, 2.0}  # nearest-neighbour: no interpolated depth values


def test_groups_and_manifest(fake_tum, tmp_path):
    seq = TumSequence(fake_tum.name, data_root=fake_tum.parent)
    specs = fixed_stride_groups(seq, size=3, stride=2, step=1)
    assert len(specs) == 2  # starts 0 and 1 (span 4 frames, 6 frames total)
    write_manifest(specs, tmp_path / "m.jsonl")
    assert read_manifest(tmp_path / "m.jsonl") == specs
    g = load_group(specs[1], SequenceCache(fake_tum.parent))
    assert g.size == 3 and g.depth.shape == (3, 480, 640)
    np.testing.assert_allclose(g.c2w[:, 0, 3], np.array([1, 3, 5]) / 30.0, atol=1e-6)
