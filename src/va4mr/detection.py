"""WP4: how well reliability scores detect failures.

Conventions:

- A **reliability** value is a score oriented so that higher means more reliable
  (``direction * value``, with the directions from :mod:`va4mr.scores`). A score that
  could not be computed (NaN, e.g. no view pair with enough matches) counts as the
  least reliable value: not being able to check a prediction is itself a warning.
- **Labels** are 1 for a failure. Detection metrics rank by unreliability, so an
  AUROC of 1 means every failure is less reliable than every success, 0.5 is chance.
- **Risk–coverage:** groups are accepted from the most reliable down. At coverage
  k/n the risk is the failure rate among the k accepted groups. Ties are broken at
  random in expectation (the cumulative loss grows linearly inside a block of tied
  values), so a constant score gets exactly the random-ranking curve. AURC is the
  mean risk over k = 1..n; E-AURC subtracts the AURC of the ideal ranking.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score


def orient(values: np.ndarray, direction: int) -> np.ndarray:
    """Reliability (higher = more reliable); NaN becomes the least reliable value."""
    r = direction * np.asarray(values, dtype=float)
    finite = np.isfinite(r)
    if not finite.any():
        return np.zeros_like(r)
    worst = r[finite].min() - 1.0
    return np.where(finite, r, worst)


def auroc(y: np.ndarray, reliability: np.ndarray) -> float:
    """Probability that a failure is ranked less reliable than a success (ties count half)."""
    y = np.asarray(y, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(-np.asarray(reliability, float))  # rank 1 = most reliable
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y: np.ndarray, reliability: np.ndarray) -> float:
    """Average precision for finding failures (chance = failure rate)."""
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    return float(average_precision_score(y, -np.asarray(reliability, float)))


def risk_coverage(loss: np.ndarray, reliability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and expected risk (mean loss of the k most reliable), k = 1..n."""
    loss = np.asarray(loss, float)
    rel = np.asarray(reliability, float)
    n = len(loss)
    order = np.argsort(-rel, kind="stable")
    rel_s, loss_s = rel[order], loss[order]
    # expected cumulative loss with random tie-breaking: linear inside each tie block
    starts = np.r_[0, np.flatnonzero(np.diff(rel_s) != 0) + 1]
    ends = np.r_[starts[1:], n]
    cum = np.empty(n)
    before = 0.0
    for a, b in zip(starts, ends):
        block = loss_s[a:b]
        cum[a:b] = before + block.mean() * np.arange(1, b - a + 1)
        before += block.sum()
    k = np.arange(1, n + 1)
    return k / n, cum / k


def aurc(loss: np.ndarray, reliability: np.ndarray) -> float:
    return float(risk_coverage(loss, reliability)[1].mean())


def ideal_aurc(loss: np.ndarray) -> float:
    """AURC of the ranking by the true loss (best possible)."""
    loss = np.asarray(loss, float)
    return aurc(loss, -loss)


def spearman(reliability: np.ndarray, quality: np.ndarray) -> float:
    """Spearman rho between reliability and a quality measure (higher = better), e.g. AUC@30."""
    ok = np.isfinite(quality)
    if ok.sum() < 3 or np.ptp(reliability[ok]) == 0:
        return np.nan
    return float(spearmanr(reliability[ok], quality[ok]).statistic)


def rank_average(df: pd.DataFrame, directions: dict[str, int]) -> np.ndarray:
    """Training-free combination: mean percentile rank of the oriented scores (higher = more reliable)."""
    ranks = [rankdata(orient(df[c].to_numpy(), d)) / len(df) for c, d in directions.items()]
    return np.mean(ranks, axis=0)


def cluster_bootstrap(
    fn: Callable[[np.ndarray], float],
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval of ``fn(row_index)`` over bootstrap resamples of whole clusters.

    Groups built from the same base group (its blur levels, its distractors) are not
    independent, so they are resampled together.
    """
    rng = np.random.default_rng(seed)
    codes, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == c) for c in range(len(codes))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        v = fn(np.concatenate([members[c] for c in pick]))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot // 2:
        return np.nan, np.nan
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def detection_row(
    y: np.ndarray,
    reliability: np.ndarray,
    quality: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    n_boot: int = 1000,
) -> dict:
    """All detection metrics of one score on one pool of groups."""
    y = np.asarray(y, bool)
    row = {
        "n": len(y),
        "n_pos": int(y.sum()),
        "base_rate": float(y.mean()) if len(y) else np.nan,
        "auroc": auroc(y, reliability),
        "auprc": auprc(y, reliability),
        "aurc": aurc(y, reliability),
        "e_aurc": aurc(y, reliability) - ideal_aurc(y),
        "spearman": spearman(reliability, quality) if quality is not None else np.nan,
    }
    if clusters is not None and n_boot > 0 and 0 < row["n_pos"] < len(y):
        row["auroc_lo"], row["auroc_hi"] = cluster_bootstrap(lambda i: auroc(y[i], reliability[i]), clusters, n_boot)
    else:
        row["auroc_lo"] = row["auroc_hi"] = np.nan
    return row


def top1_accuracy(group_ids: np.ndarray, y: np.ndarray, reliability: np.ndarray) -> float:
    """Fraction of groups whose positive view (e.g. the distractor) is the least reliable view.

    Ties at the minimum count as a fractional hit (1 / number of tied views). Groups
    without exactly one positive view are skipped.
    """
    df = pd.DataFrame({"g": group_ids, "y": np.asarray(y, bool), "r": reliability})
    hits = []
    for _, d in df.groupby("g"):
        if d.y.sum() != 1:
            continue
        low = d.r == d.r.min()
        hits.append(float(d.y[low].any()) / low.sum())
    return float(np.mean(hits)) if hits else np.nan


__all__ = [
    "orient",
    "auroc",
    "auprc",
    "risk_coverage",
    "aurc",
    "ideal_aurc",
    "spearman",
    "rank_average",
    "cluster_bootstrap",
    "detection_row",
    "top1_accuracy",
]
