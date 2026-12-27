import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from va4mr.geometry import invert_se3
from va4mr.models import OracleModel, OracleNoise
from va4mr.scores.order_stability import STAB_DIRECTIONS, order_disagreement, pair_disagreement, reverse_group

from .conftest import make_plane_group


def _poses(n: int = 6) -> np.ndarray:
    """World-to-camera poses of cameras moving sideways and turning slightly."""
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        c2w[i, :3, :3] = Rotation.from_euler("xyz", [0.02 * i, 0.06 * i, -0.01 * i]).as_matrix()
        c2w[i, :3, 3] = [0.2 * i, 0.03 * i * i, 0.05 * i]
    return invert_se3(c2w)


def test_identical_passes_agree():
    w2c = _poses()
    g, v = order_disagreement(w2c, w2c, np.full(6, 2.0), np.full(6, 2.0))
    assert set(STAB_DIRECTIONS) <= set(g)
    assert g["stab_pose_median"] < 1e-6 and g["stab_pose_mean"] < 1e-6
    assert g["stab_agree30"] == pytest.approx(1.0)
    assert g["stab_baseline_logratio"] < 1e-9
    assert np.all(v["stab_pose"] < 1e-6)


def test_gauge_and_scale_do_not_matter():
    """The second pass lives in another world frame (its own reference view) at another scale."""
    w2c = _poses()
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler("xyz", [0.4, -1.1, 2.0]).as_matrix()
    G[:3, 3] = [3.0, -2.0, 0.5]
    s = 0.37
    other = w2c @ G  # same cameras, world frame moved
    other[:, :3, 3] *= s  # ... and scaled (depth scales with it)
    g, _ = order_disagreement(w2c, other, np.full(6, 2.0), np.full(6, 2.0 * s))
    assert g["stab_pose_median"] < 1e-6
    assert g["stab_baseline_logratio"] < 1e-9


def test_one_wrong_view_is_robust_in_the_median_but_not_in_the_worst_view():
    w2c = _poses(9)
    c2w = invert_se3(w2c)
    c2w[4, :3, :3] = c2w[4, :3, :3] @ Rotation.from_rotvec(np.radians(25.0) * np.array([0, 1, 0])).as_matrix()
    g, v = order_disagreement(w2c, invert_se3(c2w), np.full(9, 2.0), np.full(9, 2.0))
    assert g["stab_pose_median"] < 1e-6  # 8 of 36 pairs disagree: the median ignores them
    assert g["stab_view_max"] == pytest.approx(25.0, abs=1e-6)
    assert int(np.argmax(v["stab_pose"])) == 4
    assert g["stab_pose_mean"] == pytest.approx(25.0 * 8 / 36, abs=1e-6)


def test_all_views_wrong_shows_in_the_median():
    w2c = _poses()
    rng = np.random.default_rng(0)
    c2w = invert_se3(w2c)
    for i in range(1, 6):
        axis = rng.normal(size=3)
        c2w[i, :3, :3] = c2w[i, :3, :3] @ Rotation.from_rotvec(np.radians(8.0) * axis / np.linalg.norm(axis)).as_matrix()
    g, _ = order_disagreement(w2c, invert_se3(c2w), np.full(6, 2.0), np.full(6, 2.0))
    assert g["stab_rot_median"] > 5.0
    assert g["stab_agree30"] < 0.8


def test_short_baselines_get_no_translation_angle():
    w2c = _poses(4)
    c2w = invert_se3(w2c)
    c2w[:, :3, 3] *= 0.01  # baselines of 2-6 mm at 2 m depth: below 3% in both passes
    close = invert_se3(c2w)
    d = pair_disagreement(close, close, 2.0, 2.0)
    assert np.isnan(d["trans"]).all() and np.isfinite(d["rot"]).all()
    # one pass with real baselines is enough for the pair to count
    d = pair_disagreement(w2c, close, 2.0, 2.0)
    assert np.isfinite(d["trans"]).all()
    assert np.nanmedian(d["baseline_logratio"]) == pytest.approx(np.log(100.0), rel=1e-6)


def test_reverse_group_reverses_every_per_view_field():
    group = make_plane_group(n=4)
    group.eval_mask[1] = False
    rev = reverse_group(group)
    assert rev.size == 4 and rev.spec is group.spec
    for k in range(4):
        assert np.array_equal(rev.images[k], group.images[3 - k])
        np.testing.assert_array_equal(rev.depth[k], group.depth[3 - k])
        np.testing.assert_array_equal(rev.c2w[k], group.c2w[3 - k])
        assert rev.view_info[k] == group.view_info[3 - k]
    assert rev.eval_mask.tolist() == [True, True, False, True]
    assert np.array_equal(reverse_group(rev).images[0], group.images[0])


def test_oracle_is_order_independent_without_noise_and_not_with():
    """End to end with the ground-truth oracle: reversed pass, back to the given order, score."""
    group = make_plane_group(n=5)

    def two_passes(model):
        fwd, rev = model.predict(group), model.predict(reverse_group(group))
        med = lambda p: np.median(p.depth.reshape(p.size, -1), axis=1)  # noqa: E731
        return order_disagreement(fwd.w2c, rev.w2c[::-1], med(fwd), med(rev)[::-1])[0]

    exact = two_passes(OracleModel())
    assert exact["stab_pose_median"] < 1e-4
    noisy = two_passes(OracleModel(OracleNoise(rot_deg=3.0)))  # different noise per pass: they disagree
    assert noisy["stab_rot_median"] > 1.0
