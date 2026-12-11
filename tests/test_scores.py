from dataclasses import replace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from va4mr.geometry import invert_se3, rotation_angle_deg
from va4mr.models import OracleModel, OracleNoise
from va4mr.scores import GROUP_DIRECTIONS, VIEW_DIRECTIONS, compute_scores
from va4mr.scores.image_scores import (
    epipolar_line_distance,
    fundamental_eight_point,
    fundamental_from_pose,
    image_scores,
    ransac_fundamental,
    sampson_distance,
    two_view_pose,
)
from va4mr.scores.model_scores import confidence_scores, depth_point_scores, multiview_scores

from .conftest import K_TUM, make_plane_group


def textured_plane_group(n: int = 4, seed: int = 0):
    """The synthetic plane group with real images: a blob texture on the plane z = 3 m."""
    group = make_plane_group(n=n)
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (1024, 1024)).astype(np.float32), (0, 0), 3)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    s = 6.0 / 1024  # the texture covers [-3, 3] m in x and y
    A = np.array([[s, 0, -3.0], [0, s, -3.0], [0, 0, 1]])  # texture pixel -> plane (X, Y, 1)
    images = []
    for k in range(n):
        w2c = invert_se3(group.c2w[k])
        R, t = w2c[:3, :3], w2c[:3, 3]
        H = group.K[k] @ np.column_stack([R[:, 0], R[:, 1], 3.0 * R[:, 2] + t]) @ A
        img = cv2.warpPerspective(tex, H, (640, 480), flags=cv2.INTER_LINEAR)
        images.append(np.repeat(img[..., None], 3, axis=2))
    return replace(group, images=images)


def test_confidence_scores():
    pred = OracleModel().predict(make_plane_group(n=3))
    pred.depth_conf[:] = np.e
    pred.depth_conf[1] = np.e**2
    g, v = confidence_scores(pred)
    np.testing.assert_allclose(v["dconf_mean"], [1, 2, 1])
    assert g["dconf_view_min"] == pytest.approx(1.0) and g["dconf_q10"] == pytest.approx(1.0)
    assert g["pconf_mean"] == pytest.approx(0.0)  # oracle confidences are 1


def test_depth_point_scores_flag_the_inconsistent_view():
    pred = OracleModel().predict(make_plane_group(n=3))
    g, v = depth_point_scores(pred)
    assert g["dp_err_median"] < 1e-5 and g["dp_agree"] == 1.0
    pred.points[1] *= 1.2  # point head 20% off for view 1 (the world origin is camera 0)
    g, v = depth_point_scores(pred)
    assert v["dp_agree"][0] == 1.0 and v["dp_agree"][2] == 1.0
    assert v["dp_agree"][1] < 0.1 and g["dp_agree_view_min"] == v["dp_agree"][1]


def test_multiview_scores_flag_a_wrong_pose():
    group = make_plane_group(n=4)
    pred = OracleModel().predict(group)
    g, v = multiview_scores(pred)
    assert g["mv_agree"] > 0.95 and g["mv_support_min"] > 0.5
    bad = OracleModel().predict(group)
    bad.w2c[2, 2, 3] -= 0.15  # camera 2 placed ~0.4 m too far forward (prediction scale 0.37)
    gb, vb = multiview_scores(bad)
    assert vb["mv_agree"][2] < 0.5 < min(vb["mv_agree"][k] for k in (0, 1))
    assert gb["mv_agree"] < g["mv_agree"]


def _two_cameras(rng):
    pts = rng.uniform([-1, -1, 3], [1, 1, 5], size=(200, 3))  # non-planar scene
    T_ji = np.eye(4)
    T_ji[:3, :3] = Rotation.from_euler("xyz", [2, -5, 1], degrees=True).as_matrix()
    T_ji[:3, 3] = [-0.3, 0.05, 0.02]
    x_i = (pts @ K_TUM.T)[:, :2] / pts[:, 2:]
    pj = pts @ T_ji[:3, :3].T + T_ji[:3, 3]
    x_j = (pj @ K_TUM.T)[:, :2] / pj[:, 2:]
    return x_i, x_j, T_ji


def test_sampson_distance_is_zero_for_the_true_pose():
    x_i, x_j, T_ji = _two_cameras(np.random.default_rng(0))
    assert sampson_distance(fundamental_from_pose(K_TUM, K_TUM, T_ji), x_i, x_j).max() < 1e-6
    # 1° about x moves points ~9 px across the (roughly horizontal) epipolar lines ...
    wrong = T_ji.copy()
    wrong[:3, :3] = Rotation.from_euler("x", 1, degrees=True).as_matrix() @ T_ji[:3, :3]
    assert np.median(sampson_distance(fundamental_from_pose(K_TUM, K_TUM, wrong), x_i, x_j)) > 4.0
    # ... but about y mostly along them: the epipolar check cannot see that part of a pose error
    wrong[:3, :3] = Rotation.from_euler("y", 1, degrees=True).as_matrix() @ T_ji[:3, :3]
    assert np.median(sampson_distance(fundamental_from_pose(K_TUM, K_TUM, wrong), x_i, x_j)) < 2.0
    # direction matters: F of the inverse pose maps the other way
    swapped = fundamental_from_pose(K_TUM, K_TUM, invert_se3(T_ji))
    assert sampson_distance(swapped, x_j, x_i).max() < 1e-6


def test_eight_point_recovers_F_from_exact_matches():
    x_i, x_j, T_ji = _two_cameras(np.random.default_rng(2))
    F = fundamental_eight_point(x_i, x_j)
    assert np.linalg.matrix_rank(F, tol=1e-9 * np.abs(F).max()) == 2
    assert epipolar_line_distance(F, x_i, x_j).max() < 1e-6
    F_true = fundamental_from_pose(K_TUM, K_TUM, T_ji)
    assert np.allclose(F / F[2, 2], F_true / F_true[2, 2], rtol=1e-5, atol=1e-8)
    # a batch of 8-point samples gives one F per sample
    Fb = fundamental_eight_point(np.stack([x_i[:8], x_i[8:16]]), np.stack([x_j[:8], x_j[8:16]]))
    assert Fb.shape == (2, 3, 3) and epipolar_line_distance(Fb, x_i, x_j).max() < 1e-4


def _noisy_with_outliers(rng, outlier_frac=0.3, noise_px=0.3):
    x_i, x_j, T_ji = _two_cameras(rng)
    x_i = x_i + rng.normal(0, noise_px, x_i.shape)
    x_j = x_j + rng.normal(0, noise_px, x_j.shape)
    out = rng.random(len(x_i)) < outlier_frac
    x_j[out] = rng.uniform([0, 0], [640, 480], (out.sum(), 2))
    return x_i, x_j, T_ji, out


def test_ransac_fundamental_rejects_outliers():
    x_i, x_j, _, out = _noisy_with_outliers(np.random.default_rng(3))
    F, inl = ransac_fundamental(x_i, x_j, thr_px=1.5)
    assert inl[~out].mean() > 0.9  # keeps the true matches ...
    assert inl[out].mean() < 0.1  # ... and drops most random ones (some fall near their line by chance)


@pytest.mark.parametrize("method", ["8pt", "5pt"])
def test_two_view_pose_recovers_the_relative_pose(method):
    x_i, x_j, T_ji = _two_cameras(np.random.default_rng(1))
    R, t, n_in = two_view_pose(x_i, x_j, K_TUM, K_TUM, method=method)
    assert n_in > 150
    assert rotation_angle_deg(R.T @ T_ji[:3, :3]) < 0.05
    cos = t @ T_ji[:3, 3] / np.linalg.norm(T_ji[:3, 3])
    assert cos > np.cos(np.radians(0.5))


def test_eight_point_pose_with_noise_and_outliers():
    """0.3 px noise, 30% outliers: rotation within a fraction of a degree (median over seeds).

    The translation direction is less certain (small baseline, narrow field of view).
    OpenCV's 5-point RANSAC returns a minimal-sample solution and is noisier here
    (median ~1° rotation), the 8-point pipeline re-fits on all inliers.
    """
    rot, trans = [], []
    for seed in range(5):
        x_i, x_j, T_ji, _ = _noisy_with_outliers(np.random.default_rng(100 + seed))
        R, t, _ = two_view_pose(x_i, x_j, K_TUM, K_TUM, thr_px=1.5, method="8pt")
        rot.append(rotation_angle_deg(R.T @ T_ji[:3, :3]))
        trans.append(np.degrees(np.arccos(np.clip(t @ T_ji[:3, 3] / np.linalg.norm(T_ji[:3, 3]), -1, 1))))
    assert np.median(rot) < 0.5 and np.median(trans) < 5.0


def test_epipolar_check_on_rendered_images():
    group = textured_plane_group()
    good = OracleModel().predict(group)
    g, v = image_scores(good, group.images)
    assert g["epi_pairs_frac"] == 1.0 and g["in_matches_min"] > 100
    assert g["epi_inlier"] > 0.9 and g["epi_sampson"] < 0.5
    bad = OracleModel(OracleNoise(rot_deg=3.0)).predict(group)
    gb, _ = image_scores(bad, group.images)
    assert gb["epi_inlier"] < 0.3 and gb["epi_sampson"] > 3.0
    # the scene is one plane: the 8-point reference is degenerate there, the 5-point one is not
    assert g["ref5_rot_err"] < 0.5 and gb["ref5_rot_err"] > 2.0


def test_unrelated_view_has_no_matches():
    group = textured_plane_group()
    other = textured_plane_group(seed=7).images[0]  # a different texture
    group = replace(group, images=[*group.images[:2], other, group.images[3]])
    g, v = image_scores(OracleModel().predict(group), group.images)
    assert v["in_matches"][2] < 15 <= min(v["in_matches"][k] for k in (0, 1, 3))
    assert np.isnan(v["epi_inlier"][2])  # no pair of view 2 is evaluable
    assert g["in_matches_min"] == v["in_matches"][2]


def test_compute_scores_columns_match_directions():
    group = textured_plane_group(n=3)
    g, views = compute_scores(OracleModel().predict(group), group.images)
    assert set(g) == set(GROUP_DIRECTIONS)
    assert len(views) == 3 and set(views[0]) - {"view"} == set(VIEW_DIRECTIONS)
    g_model_only, _ = compute_scores(OracleModel().predict(group))
    assert "epi_inlier" not in g_model_only and "mv_agree" in g_model_only
