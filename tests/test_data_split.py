"""Tests for Sparkov cleaning (src.data.load) and the time-based split (src.data.split)."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.load import PII_COLUMNS, TIME_COLUMN, clean_sparkov
from src.data.split import split_summary, time_split, validation_cutoff


def _raw_frame(start: str, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """Build a small frame in the raw Sparkov CSV format, deliberately out of time order."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=n, freq="h")[rng.permutation(n)]
    return pd.DataFrame(
        {
            "Unnamed: 0": range(n),
            "trans_date_trans_time": times.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": rng.choice([4000123412341234, 30012345678901], size=n),
            "merchant": "fraud_Acme Ltd",
            "category": "grocery_pos",
            "amt": rng.uniform(1, 500, n).round(2),
            "first": "Jane",
            "last": "Doe",
            "gender": "F",
            "street": "1 Main St",
            "city": "Springfield",
            "state": "IL",
            "zip": 1234,
            "lat": 40.0,
            "long": -89.0,
            "city_pop": 1000,
            "job": "Engineer",
            "dob": "1980-01-01",
            "trans_num": [f"t{i:05d}" for i in range(n)],
            "unix_time": 1325376018,
            "merch_lat": 40.1,
            "merch_long": -89.1,
            "is_fraud": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def frames():
    train = clean_sparkov(_raw_frame("2019-01-01", 200))
    test = clean_sparkov(_raw_frame("2019-02-01", 50, seed=7))
    return train, test


def test_clean_drops_pii_and_redundant_columns(frames):
    train, _ = frames
    for col in (*PII_COLUMNS, "unix_time", "Unnamed: 0", "trans_date_trans_time"):
        assert col not in train.columns


def test_clean_sorts_by_time_and_parses_types(frames):
    train, _ = frames
    assert train[TIME_COLUMN].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(train[TIME_COLUMN])
    assert train["merchant"].astype(str).eq("Acme Ltd").all()
    assert train["zip"].eq("01234").all()
    assert train["cc_num"].map(type).eq(str).all()


def test_split_is_chronological_and_disjoint(frames):
    splits = time_split(*frames)
    assert splits.train[TIME_COLUMN].max() < splits.val[TIME_COLUMN].min()
    assert splits.val[TIME_COLUMN].max() < splits.test[TIME_COLUMN].min()
    ids = [set(df["trans_num"]) for _, df in splits.items()]
    assert len(ids[0] & ids[1]) == 0
    assert sum(len(s) for s in ids[:2]) == len(frames[0])


def test_validation_is_last_15_percent_of_period(frames):
    train_full, test = frames
    splits = time_split(train_full, test)
    start, end = train_full[TIME_COLUMN].min(), train_full[TIME_COLUMN].max()
    expected = start + (end - start) * 0.85
    assert validation_cutoff(train_full[TIME_COLUMN]) == expected
    assert (splits.val[TIME_COLUMN] >= expected).all()
    assert (splits.train[TIME_COLUMN] < expected).all()


def test_split_rejects_overlapping_periods(frames):
    train, _ = frames
    with pytest.raises(ValueError, match="overlaps"):
        time_split(train, train)


def test_validation_cutoff_rejects_bad_fraction(frames):
    with pytest.raises(ValueError):
        validation_cutoff(frames[0][TIME_COLUMN], 1.5)


def test_split_summary_counts(frames):
    splits = time_split(*frames)
    summary = split_summary(splits)
    assert list(summary["split"]) == ["train", "val", "test"]
    assert summary["rows"].sum() == len(frames[0]) + len(frames[1])
    assert summary.loc[0, "fraud"] == splits.train["is_fraud"].sum()


_PROCESSED = [config.PROCESSED_DIR / f"{n}.parquet" for n in ("train", "val", "test")]


@pytest.mark.skipif(not all(p.exists() for p in _PROCESSED), reason="run python -m src.run_split first")
def test_processed_outputs_are_chronological_and_pii_free():
    train, val, test = (pd.read_parquet(p) for p in _PROCESSED)
    assert train[TIME_COLUMN].max() < val[TIME_COLUMN].min() < test[TIME_COLUMN].min()
    for df in (train, val, test):
        assert df[TIME_COLUMN].is_monotonic_increasing
        assert not set(PII_COLUMNS) & set(df.columns)
    all_ids = pd.concat([train["trans_num"], val["trans_num"], test["trans_num"]])
    assert all_ids.is_unique
