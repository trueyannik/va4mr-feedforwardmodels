import numpy as np
import pytest

from va4mr.evaluation import evaluate_group
from va4mr.metrics.pose import auc, pose_metrics
from va4mr.models import OracleModel, OracleNoise, Prediction


def test_auc_definition():
    assert auc(np.array([0.5, 0.5]), 30) == 1.0
    assert auc(np.array([100.0]), 30) == 0.0
    assert auc(np.array([2.5]), 5) == pytest.approx(3 / 5)  # passes thresholds 3, 4, 5
    assert np.isnan(auc(np.array([np.nan]), 5))


def test_oracle_without_noise_is_perfect(plane_group):
    pred = OracleModel(OracleNoise()).predict(plane_group)
    assert pred.depth.shape == (4, 392, 518)
    row, views = evaluate_group(pred, plane_group)
    assert row["rre_max"] < 1e-6
    assert row["rte_max"] < 1e-4
    assert row["auc5"] == 1.0
    assert row["ate_rmse"] < 1e-6
    assert row["abs_rel"] < 1e-3 and row["abs_rel_group"] < 1e-3 and row["delta1_group"] == 1.0
    assert row["scale_spread"] < 1e-3
    assert row["pt_err_median"] < 1e-3  # float32 storage of points
    assert row["focal_err"] < 1e-12
    assert len(views) == 4 and all(v["is_eval"] for v in views)


def test_oracle_rotation_noise_is_measured(plane_group):
    pred = OracleModel(OracleNoise(rot_deg=5.0)).predict(plane_group)
    pose, per_view = pose_metrics(pred.w2c, plane_group.c2w)
    # pairs with the (unperturbed) first view have exactly 5 degrees of rotation error
    assert per_view["rre_max"][0] == pytest.approx(5.0, abs=1e-6)
    assert 0.0 < pose["rre_mean"] <= 10.0
    assert pose["auc30"] < 1.0


def test_oracle_depth_noise_is_measured(plane_group):
    row, _ = evaluate_group(OracleModel(OracleNoise(depth_rel=0.1)).predict(plane_group), plane_group)
    assert 0.05 < row["abs_rel"] < 0.15
    assert row["rre_max"] < 1e-6  # depth noise does not touch poses


def test_distractor_views_are_excluded(plane_group):
    pred = OracleModel(OracleNoise()).predict(plane_group)
    pred.w2c[2] = np.eye(4)  # garbage pose for view 2
    bad, _ = evaluate_group(pred, plane_group)
    plane_group.eval_mask[2] = False
    good, views = evaluate_group(pred, plane_group)
    assert bad["rre_max"] > 1.0 and good["rre_max"] < 1e-6
    assert good["n_eval_views"] == 3 and not views[2]["is_eval"] and "rre_mean" not in views[2]


def test_prediction_save_load(plane_group, tmp_path):
    pred = OracleModel(OracleNoise(rot_deg=1.0)).predict(plane_group)
    pred.depth_conf[0, 0, 0] = 1e6  # VGGT confidences can be large
    pred.save(tmp_path / "p.npz")
    back = Prediction.load(tmp_path / "p.npz")
    np.testing.assert_array_equal(back.w2c, pred.w2c)
    assert back.transform == pred.transform and back.model == "oracle"
    assert back.extras["noise"]["rot_deg"] == 1.0
    np.testing.assert_allclose(back.depth, pred.depth, rtol=1e-3)
    assert back.depth_conf[0, 0, 0] == 1e6
    row_a, _ = evaluate_group(pred, plane_group)
    row_b, _ = evaluate_group(back, plane_group)
    assert row_b["rre_mean"] == pytest.approx(row_a["rre_mean"])
