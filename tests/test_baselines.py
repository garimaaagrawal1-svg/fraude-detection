"""Tests for baseline pipeline construction (src.models.baselines) on small synthetic data."""

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE

from src.models.baselines import ENSEMBLE, Spec, all_specs, build_pipeline, supports


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 4))
    y = (rng.random(400) < 0.1).astype(int)
    X[y == 1] += 1.5
    return X, y


def test_spec_grid():
    specs = all_specs()
    assert len(specs) == 6 * 4 - 1 + 1  # knn has no class_weight; plus the ensemble
    assert Spec(ENSEMBLE, "undersample") in specs
    assert not supports("knn", "class_weight")
    assert Spec("knn", "none").subsampled and not Spec("xgboost", "none").subsampled


def test_sampler_only_in_requested_strategies(data):
    X, y = data
    assert "sample" not in build_pipeline(Spec("logreg", "none"), y).named_steps
    assert "sample" not in build_pipeline(Spec("logreg", "class_weight"), y).named_steps
    assert isinstance(build_pipeline(Spec("logreg", "smote"), y).named_steps["sample"], SMOTE)


def test_xgboost_scale_pos_weight(data):
    _, y = data
    clf = build_pipeline(Spec("xgboost", "class_weight"), y).named_steps["clf"]
    assert clf.get_params()["scale_pos_weight"] == pytest.approx((y == 0).sum() / (y == 1).sum())
    plain = build_pipeline(Spec("xgboost", "none"), y).named_steps["clf"]
    assert plain.get_params()["scale_pos_weight"] == 1.0


def test_resampling_does_not_touch_prediction_rows(data):
    X, y = data
    pipe = build_pipeline(Spec("logreg", "smote"), y).fit(X, y)
    assert pipe.predict_proba(X[:37]).shape == (37, 2)


@pytest.mark.parametrize("spec", [Spec("svm", "class_weight"), Spec(ENSEMBLE, "undersample"),
                                  Spec("knn", "undersample")])
def test_pipelines_fit_and_score(data, spec):
    X, y = data
    scores = build_pipeline(spec, y).fit(X, y).predict_proba(X)[:, 1]
    assert scores.min() >= 0 and scores.max() <= 1
