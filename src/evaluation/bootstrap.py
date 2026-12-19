"""Bootstrap confidence intervals for PR-AUC (average precision).

Each model's scores are sorted once; a resample is then just a vector of row weights (how many times each row was drawn),
and average precision under those weights needs only cumulative sums. This is exact (it matches scikit-learn's weighted
``average_precision_score``) and about a hundred times faster than re-sorting for every resample.

Two kinds of resample:

- **by group** (default use: cards). Whole cards are drawn with replacement, with all their transactions. Fraud arrives in
  bursts on a card, so transactions of one card are not independent, and resampling single rows would give intervals that
  are too narrow.
- **by row**: single transactions drawn with replacement, shown for comparison.

All models are scored on the same resamples, so differences between two models can be given a paired confidence interval.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.config import SEED


class RankedScores:
    """Scores of one model sorted once, so average precision under any row weighting is cheap.

    Args:
        y: 0/1 labels.
        scores: model scores (higher = more likely fraud); ties are respected.
    """

    def __init__(self, y: np.ndarray, scores: np.ndarray) -> None:
        scores = np.asarray(scores, dtype="float64")
        self.order = np.argsort(-scores, kind="stable")
        s = scores[self.order]
        self.y = np.asarray(y, dtype="float64")[self.order]
        self.group_end = np.r_[s[1:] != s[:-1], True]  # last row of each run of tied scores

    def average_precision(self, weights: np.ndarray | None = None) -> float:
        """Average precision with optional per-row weights given in the original row order (NaN if no weighted positive)."""
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, dtype="float64")[self.order]
        tp = np.cumsum(w * self.y)[self.group_end]
        fp = np.cumsum(w * (1.0 - self.y))[self.group_end]
        if tp[-1] <= 0:
            return float("nan")
        denominator = tp + fp
        precision = np.divide(tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
        recall = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def draw_weights(n_rows: int, rng: np.random.Generator, groups: np.ndarray | None = None) -> np.ndarray:
    """Row weights of one bootstrap resample.

    Without ``groups`` rows are drawn with replacement. With ``groups`` (an integer id per row, for example the card) whole
    groups are drawn with replacement and every row of a drawn group gets that group's draw count.
    """
    if groups is None:
        return np.bincount(rng.integers(0, n_rows, n_rows), minlength=n_rows).astype("float64")
    n_groups = int(groups.max()) + 1
    counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
    return counts[groups].astype("float64")


def bootstrap_average_precision(ranked: dict[str, RankedScores], n_rows: int, groups: np.ndarray | None = None,
                                n_boot: int = 1000, seed: int = SEED) -> dict[str, np.ndarray]:
    """Average precision of every model on ``n_boot`` shared resamples: ``{model: array of n_boot values}``."""
    rng = np.random.default_rng(seed)
    out = {name: np.empty(n_boot) for name in ranked}
    for i in range(n_boot):
        w = draw_weights(n_rows, rng, groups)
        for name, r in ranked.items():
            out[name][i] = r.average_precision(w)
    return out


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval of bootstrap values (NaN resamples are ignored)."""
    v = np.asarray(values)[~np.isnan(values)]
    tail = (1.0 - level) / 2.0 * 100.0
    return float(np.percentile(v, tail)), float(np.percentile(v, 100.0 - tail))


def recall_at_precision(y: np.ndarray, scores: np.ndarray, precision: float = 0.8) -> float:
    """Highest recall reachable at a precision of at least ``precision`` (0 if that precision is never reached)."""
    p, r, _ = precision_recall_curve(y, scores)
    reached = r[p >= precision]
    return float(reached.max()) if len(reached) else 0.0
