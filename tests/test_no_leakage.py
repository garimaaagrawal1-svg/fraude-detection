"""Leakage checks on the real pipeline outputs (run ``python -m src.run_data`` first).

- Sparkov splits are strictly ordered in time: max(train) < min(val) < min(test).
- No transaction id (Sparkov ``trans_num``, ULB ``row_id``) appears in two splits.
- Every scaler and encoder was fit on the training rows only.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.load import TIME_COLUMN
from src.data.preprocess import NUMERIC_FEATURES, PII_COLUMNS, ULB_SCALED_FEATURES
from src.run_data import (
    SPARKOV_ENCODER_PATH,
    SPARKOV_SCALER_PATH,
    ULB_SCALER_PATH,
    processed_path,
)

SPLITS = ("train", "val", "test")
_REQUIRED = [processed_path(d, s) for d in ("sparkov", "ulb") for s in SPLITS] + [
    SPARKOV_ENCODER_PATH, SPARKOV_SCALER_PATH, ULB_SCALER_PATH]

pytestmark = pytest.mark.skipif(not all(p.exists() for p in _REQUIRED),
                                reason="run python -m src.run_data first")


@pytest.fixture(scope="module")
def sparkov():
    return {s: pd.read_parquet(processed_path("sparkov", s)) for s in SPLITS}


@pytest.fixture(scope="module")
def ulb():
    return {s: pd.read_parquet(processed_path("ulb", s)) for s in SPLITS}


def test_sparkov_time_order(sparkov):
    assert sparkov["train"][TIME_COLUMN].max() < sparkov["val"][TIME_COLUMN].min()
    assert sparkov["val"][TIME_COLUMN].max() < sparkov["test"][TIME_COLUMN].min()


def test_sparkov_no_trans_num_in_two_splits(sparkov):
    ids = pd.concat([sparkov[s]["trans_num"] for s in SPLITS])
    assert ids.is_unique


def test_sparkov_has_no_pii(sparkov):
    for df in sparkov.values():
        assert not set(PII_COLUMNS) & set(df.columns)


def test_sparkov_scaler_fit_on_train_only(sparkov):
    scaler = joblib.load(SPARKOV_SCALER_PATH)
    train = sparkov["train"]
    assert scaler.n_samples_seen_ == len(train)
    np.testing.assert_allclose(scaler.mean_, train[list(NUMERIC_FEATURES)].mean(), rtol=1e-9)
    np.testing.assert_allclose(scaler.var_, train[list(NUMERIC_FEATURES)].var(ddof=0), rtol=1e-9)


def test_sparkov_encoder_fit_on_train_categories(sparkov):
    encoder = joblib.load(SPARKOV_ENCODER_PATH)
    assert list(encoder.categories_[0]) == sorted(sparkov["train"]["category"].astype(str).unique())


def test_ulb_no_row_in_two_splits(ulb):
    ids = pd.concat([ulb[s]["row_id"] for s in SPLITS])
    assert ids.is_unique


def test_ulb_scaler_fit_on_train_only(ulb):
    scaler = joblib.load(ULB_SCALER_PATH)
    train = ulb["train"]
    assert scaler.n_samples_seen_ == len(train)
    np.testing.assert_allclose(scaler.mean_, train[list(ULB_SCALED_FEATURES)].mean(), rtol=1e-9)
