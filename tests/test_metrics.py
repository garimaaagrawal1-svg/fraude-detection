"""Metrics on a tiny example whose answers are worked out by hand.

y      = [0,   0,   1,    1  ]
scores = [0.1, 0.4, 0.35, 0.8]
At threshold 0.5: predictions [0,0,0,1] -> tp=1, fp=0, fn=1, tn=2; precision 1, recall 0.5, F1 2/3.
ROC-AUC: of the 4 (positive, negative) pairs, 3 are ranked correctly -> 0.75.
Average precision: ranks 0.8(+), 0.4(-), 0.35(+), 0.1(-) -> 0.5*1 + 0.5*(2/3) = 5/6.
Best-F1 threshold: 0.35 gives p=2/3, r=1, F1=0.8 (0.8 -> 0.667, 0.4 -> 0.5, 0.1 -> 0.667).
"""

import numpy as np
import pytest

from src.evaluation.metrics import best_f1_threshold, compute_metrics

Y = np.array([0, 0, 1, 1])
S = np.array([0.1, 0.4, 0.35, 0.8])


def test_metrics_at_default_threshold():
    m = compute_metrics(Y, S)
    assert m["threshold"] == 0.5
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 1, 1)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["pr_auc"] == pytest.approx(5 / 6)


def test_threshold_is_inclusive():
    m = compute_metrics(Y, S, threshold=0.35)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 0, 2)
    assert m["f1"] == pytest.approx(0.8)


def test_best_f1_threshold():
    assert best_f1_threshold(Y, S) == pytest.approx(0.35)


def test_no_positive_predictions_gives_zero_not_error():
    m = compute_metrics(Y, S, threshold=0.99)
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0
    assert m["tp"] == 0 and m["fn"] == 2
