"""Unit tests for loading-independent pipeline logic, on small synthetic frames."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.load import TIME_COLUMN
from src.data.preprocess import (
    NUMERIC_FEATURES,
    PII_COLUMNS,
    fit_sparkov_transformers,
    haversine_km,
    preprocess_sparkov,
    transform_sparkov,
)
from src.data.split import sparkov_time_split, ulb_stratified_split, validation_cutoff


def _sparkov_frame(start: str, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """A small frame shaped like ``load_sparkov`` output, sorted by time."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        TIME_COLUMN: pd.date_range(start, periods=n, freq="h"),
        "cc_num": rng.choice(["4000123412341234", "30012345678901"], size=n),
        "merchant": "fraud_Acme Ltd",
        "category": pd.Categorical(rng.choice(["grocery_pos", "travel"], size=n)),
        "amt": rng.uniform(1, 500, n),
        "first": "Jane", "last": "Doe", "street": "1 Main St",
        "gender": pd.Categorical(rng.choice(["F", "M"], size=n)),
        "city": "Springfield", "state": "IL", "zip": "01234",
        "lat": 40.0, "long": -89.0, "city_pop": 1000, "job": "Engineer",
        "dob": pd.Timestamp("1980-01-01"),
        "trans_num": [f"{start}-{i}" for i in range(n)],
        "unix_time": 1325376018,
        "merch_lat": 41.0, "merch_long": -89.0,
        "is_fraud": rng.integers(0, 2, n).astype("int8"),
    })


def test_haversine_one_degree_latitude():
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.01)
    assert haversine_km(10, 20, 10, 20) == 0


def test_preprocess_drops_pii_and_derives_features():
    df = preprocess_sparkov(_sparkov_frame("2019-01-01", 30))
    assert not set(PII_COLUMNS) & set(df.columns)
    assert "unix_time" not in df.columns
    assert {"cc_num", "merchant", "trans_num", "category"} <= set(df.columns)
    assert df["merchant"].eq("Acme Ltd").all()
    assert df["hour"].tolist()[:3] == [0, 1, 2]
    assert df["age"].iloc[0] == pytest.approx(39.0, abs=0.01)
    assert df["log_amt"].equals(np.log1p(df["amt"]))
    assert df["distance_km"].iloc[0] == pytest.approx(111.19, abs=0.01)
    assert set(df["is_male"]) <= {0, 1}


def test_transformers_fit_on_train_only():
    train = preprocess_sparkov(_sparkov_frame("2019-01-01", 100))
    other = preprocess_sparkov(_sparkov_frame("2019-03-01", 40, seed=7))
    other["amt"] *= 10
    tf = fit_sparkov_transformers(train)
    assert tf.scaler.n_samples_seen_ == len(train)
    np.testing.assert_allclose(tf.scaler.mean_, train[list(NUMERIC_FEATURES)].mean())
    out_train = transform_sparkov(train, tf)
    out_other = transform_sparkov(other, tf)
    assert out_train["amt_scaled"].mean() == pytest.approx(0, abs=1e-9)
    assert out_other["amt_scaled"].mean() > 1
    assert "category" in out_train.columns and "cat_travel" in out_train.columns


def test_unseen_category_is_all_zero():
    train = preprocess_sparkov(_sparkov_frame("2019-01-01", 50))
    tf = fit_sparkov_transformers(train)
    other = preprocess_sparkov(_sparkov_frame("2019-03-01", 5))
    other["category"] = "brand_new"
    cat_cols = [c for c in transform_sparkov(other, tf).columns if c.startswith("cat_")]
    assert transform_sparkov(other, tf)[cat_cols].to_numpy().sum() == 0


def test_sparkov_split_last_15_percent_of_period():
    train_full = _sparkov_frame("2019-01-01", 200)
    test = _sparkov_frame("2019-02-01", 50)
    s = sparkov_time_split(train_full, test)
    cutoff = validation_cutoff(train_full[TIME_COLUMN])
    assert cutoff == train_full[TIME_COLUMN].min() + (train_full[TIME_COLUMN].max() - train_full[TIME_COLUMN].min()) * 0.85
    assert (s.train[TIME_COLUMN] < cutoff).all() and (s.val[TIME_COLUMN] >= cutoff).all()
    assert len(s.train) + len(s.val) == len(train_full)


def test_sparkov_split_rejects_overlap():
    df = _sparkov_frame("2019-01-01", 20)
    with pytest.raises(ValueError, match="overlaps"):
        sparkov_time_split(df, df)


def test_ulb_split_is_stratified_70_15_15():
    rng = np.random.default_rng(config.SEED)
    n = 2000
    df = pd.DataFrame({"row_id": range(n), "Time": np.arange(n, dtype=float),
                       "Amount": rng.uniform(0, 100, n), "Class": (np.arange(n) % 20 == 0).astype("int8")})
    s = ulb_stratified_split(df)
    assert [len(x) for _, x in s.items()] == [1400, 300, 300]
    for _, part in s.items():
        assert part["Class"].mean() == pytest.approx(0.05, abs=0.005)
    ids = [set(x["row_id"]) for _, x in s.items()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    again = ulb_stratified_split(df)
    assert again.test["row_id"].tolist() == s.test["row_id"].tolist()
