import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from va4mr.geometry import (
    angle_between_deg,
    apply_sim3,
    covisibility,
    depth_to_world,
    invert_se3,
    pose_from_tq,
    project_points,
    rotation_angle_deg,
    transform_points,
    umeyama,
    unproject_depth,
)
from va4mr.image_ops import ImageTransform, vggt_crop_transform

from .conftest import K_TUM, plane_depth


def test_invert_se3_roundtrip():
    T = pose_from_tq(np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 0.5]]), Rotation.random(2, random_state=0).as_quat())
    np.testing.assert_allclose(invert_se3(T) @ T, np.tile(np.eye(4), (2, 1, 1)), atol=1e-12)


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(100, 3))
    R = Rotation.random(random_state=1).as_matrix()
    s, t = 2.5, np.array([0.3, -1.0, 4.0])
    dst = apply_sim3(src, s, R, t)
    s_est, R_est, t_est = umeyama(src, dst)
    assert abs(s_est - s) < 1e-9
    np.testing.assert_allclose(R_est, R, atol=1e-9)
    np.testing.assert_allclose(t_est, t, atol=1e-9)


def test_angles():
    R = Rotation.from_rotvec([0, 0, np.radians(30)]).as_matrix()
    assert abs(rotation_angle_deg(R) - 30) < 1e-9
    assert abs(angle_between_deg(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) - 90) < 1e-9
    assert np.isnan(angle_between_deg(np.zeros(3), np.array([0, 1.0, 0])))


def test_unproject_project_roundtrip():
    depth = np.full((48, 64), 2.0)
    pts = unproject_depth(depth, K_TUM)
    uv, z = project_points(pts.reshape(-1, 3), K_TUM)
    v, u = np.meshgrid(np.arange(48), np.arange(64), indexing="ij")
    np.testing.assert_allclose(uv[:, 0], u.ravel(), atol=1e-9)
    np.testing.assert_allclose(uv[:, 1], v.ravel(), atol=1e-9)
    np.testing.assert_allclose(z, 2.0)


def test_depth_to_world_batched():
    c2w = pose_from_tq(np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([[0, 0, 0, 1.0]] * 2))
    depth = np.ones((2, 4, 5))
    pts = depth_to_world(depth, np.repeat(K_TUM[None], 2, 0), c2w)
    np.testing.assert_allclose(pts[1] - pts[0], np.broadcast_to([1.0, 0, 0], (4, 5, 3)))
    np.testing.assert_allclose(transform_points(np.eye(4), pts[0]), pts[0])


def test_covisibility_plane():
    H, W = 120, 160
    K = K_TUM.copy()
    K[:2] /= 4
    c2w_a = np.eye(4)
    c2w_b = pose_from_tq(np.array([0.5, 0, 0]), np.array([0, 0, 0, 1.0]))  # 0.5 m to the right
    da, db = plane_depth(K, c2w_a, H, W), plane_depth(K, c2w_b, H, W)
    self_vis = covisibility(da, K, c2w_a, da, K, invert_se3(c2w_a))
    assert self_vis["in_view"] == 1.0 and self_vis["consistent"] == 1.0
    ab = covisibility(da, K, c2w_a, db, K, invert_se3(c2w_b))
    assert 0.3 < ab["in_view"] < 1.0
    assert abs(ab["consistent"] - ab["in_view"]) < 1e-9  # a plane has no occlusions
    # holes in the target view are unknown, not inconsistent
    db_holes = db.copy()
    db_holes[::2] = 0.0
    assert covisibility(da, K, c2w_a, db_holes, K, invert_se3(c2w_b))["consistent"] == pytest.approx(ab["consistent"])
    # camera facing away sees nothing
    c2w_c = pose_from_tq(np.zeros(3), Rotation.from_euler("y", 180, degrees=True).as_quat())
    assert covisibility(da, K, c2w_a, db, K, invert_se3(c2w_c))["in_view"] == 0.0


def test_vggt_crop_transform_tum():
    tf = vggt_crop_transform(640, 480)
    assert (tf.width, tf.height, tf.crop_y) == (518, 392, 0)
    portrait = vggt_crop_transform(480, 640)
    assert (portrait.width, portrait.height) == (518, 518) and portrait.crop_y > 0


def test_intrinsics_follow_image_transform():
    """Projecting with the transformed K equals transforming the projected pixel."""
    tf = ImageTransform(640, 480, 320, 252, crop_x=3, crop_y=5, out_width=300, out_height=240)
    pts = np.array([[0.3, -0.2, 2.0], [-0.5, 0.4, 3.0]])
    uv0, _ = project_points(pts, K_TUM)
    uv1, _ = project_points(pts, tf.apply_intrinsics(K_TUM))
    expected_u = (uv0[:, 0] + 0.5) * tf.scale_x - 0.5 - tf.crop_x
    expected_v = (uv0[:, 1] + 0.5) * tf.scale_y - 0.5 - tf.crop_y
    np.testing.assert_allclose(uv1[:, 0], expected_u)
    np.testing.assert_allclose(uv1[:, 1], expected_v)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    assert tf.apply_image(img).shape == (240, 300, 3)
    assert tf.apply_depth(np.ones((480, 640))).shape == (240, 300)
