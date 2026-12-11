import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from va4mr.detection import (
    aurc,
    auroc,
    cluster_bootstrap,
    detection_row,
    ideal_aurc,
    orient,
    rank_average,
    risk_coverage,
    top1_accuracy,
)


def test_orient_flips_direction_and_puts_nan_last():
    r = orient(np.array([1.0, np.nan, 3.0]), -1)
    assert r[0] > r[2] > r[1]


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.2
    rel = np.round(rng.normal(size=300) - 0.8 * y, 1)  # failures less reliable, many ties
    assert auroc(y, rel) == pytest.approx(roc_auc_score(y, -rel))
    assert auroc(y, -rel) == pytest.approx(1 - auroc(y, rel))
    assert np.isnan(auroc(np.zeros(5, bool), rel[:5]))


def test_risk_coverage_ideal_constant_and_reversed():
    y = np.array([0, 0, 0, 1, 1], float)
    cov, risk = risk_coverage(y, -y)  # ideal: successes first
    assert np.allclose(cov, [0.2, 0.4, 0.6, 0.8, 1.0])
    assert np.allclose(risk, [0, 0, 0, 1 / 4, 2 / 5])
    assert aurc(y, -y) == pytest.approx(ideal_aurc(y))
    # a constant score is a random ranking: risk equals the failure rate at every coverage
    _, risk = risk_coverage(y, np.zeros(5))
    assert np.allclose(risk, 0.4)
    # the worst ranking accepts the failures first
    _, risk = risk_coverage(y, y)
    assert np.allclose(risk, [1, 1, 2 / 3, 2 / 4, 2 / 5])


def test_rank_average_follows_the_directions():
    df = pd.DataFrame({"conf": [3.0, 2.0, 1.0], "err": [0.1, 0.2, np.nan]})
    r = rank_average(df, {"conf": +1, "err": -1})
    assert r[0] > r[1] > r[2]


def test_cluster_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.random(200) < 0.3
    rel = rng.normal(size=200) - 1.0 * y
    clusters = np.repeat(np.arange(50), 4)
    lo, hi = cluster_bootstrap(lambda i: auroc(y[i], rel[i]), clusters, n_boot=200)
    assert lo < auroc(y, rel) < hi
    assert (lo, hi) == cluster_bootstrap(lambda i: auroc(y[i], rel[i]), clusters, n_boot=200)


def test_detection_row_perfect_score():
    y = np.array([0, 0, 1, 0, 1, 0], bool)
    row = detection_row(y, -y.astype(float), quality=1.0 - y, clusters=np.arange(6), n_boot=100)
    assert row["auroc"] == 1.0 and row["auprc"] == 1.0
    assert row["e_aurc"] == pytest.approx(0.0) and row["spearman"] == pytest.approx(1.0)
    assert row["n_pos"] == 2 and row["base_rate"] == pytest.approx(1 / 3)


def test_top1_accuracy_counts_ties_fractionally():
    g = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    y = np.array([0, 1, 0, 1, 0, 0, 0, 0], bool)  # group 2 has no positive view: skipped
    rel = np.array([0.9, 0.1, 0.5, 0.2, 0.2, 0.8, 0.1, 0.3])
    # group 0: hit; group 1: tie between views 3 and 4 -> 1/2
    assert top1_accuracy(g, y, rel) == pytest.approx(0.75)
