"""Tests for card-history features.

1. A literal hand-worked example (numbers worked out on paper).
2. An independent slow reference (plain loops over explicitly earlier rows) matches the vectorised
   code on a synthetic frame that includes same-second ties.
3. No look-ahead: editing, deleting or reordering later rows, or flipping labels, never changes the
   features of earlier rows.
4. The same checks on real cards, if ``python -m src.run_features`` has been run.
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.preprocess import haversine_km
from src.features.build import ENGINEERED_FEATURES, INPUT_COLUMNS, compute_features, features_path

KM_PER_DEGREE = 111.195  # 6371.0088 km * pi / 180


def _row(card, time, amt, category, merchant, dist, lat, lon, num, fraud=0):
    return {"cc_num": card, "trans_time": pd.Timestamp(time), "trans_num": num, "amt": amt,
            "category": category, "merchant": merchant, "distance_km": dist,
            "merch_lat": lat, "merch_long": lon, "is_fraud": fraud}


# ---------------------------------------------------------------------------- reference

def reference_row(df: pd.DataFrame, i: int) -> dict:
    """Features of row ``i`` computed the slow, obvious way from rows strictly earlier in time."""
    r = df.iloc[i]
    t = r["trans_time"]
    prior = df[(df["cc_num"] == r["cc_num"]) & (df["trans_time"] < t)]
    n = len(prior)
    nan = float("nan")
    amts = prior["amt"].to_numpy()
    mean = amts.mean() if n else nan
    std = amts.std(ddof=1) if n >= 2 else nan
    same_cat = prior[prior["category"] == r["category"]]
    w1 = prior[prior["trans_time"] >= t - pd.Timedelta(hours=1)]
    w24 = prior[prior["trans_time"] >= t - pd.Timedelta(hours=24)]
    out = {
        "card_amt_mean": mean,
        "card_amt_std": std,
        "amt_zscore": (r["amt"] - mean) / std if n >= 2 and std > 1e-9 else nan,
        "amt_over_card_median": r["amt"] / np.median(amts) if n else nan,
        "is_new_category": int(len(same_cat) == 0),
        "card_category_spend_share": same_cat["amt"].sum() / amts.sum() if n and amts.sum() > 0 else nan,
        "card_txn_count": n,
        "card_txn_1h": len(w1),
        "card_txn_24h": len(w24),
        "card_amt_24h": w24["amt"].sum(),
        "is_night": int(t.hour >= 22 or t.hour < 5),
        "is_new_merchant": int((prior["merchant"] == r["merchant"]).sum() == 0),
    }
    if n:
        last = prior[prior["trans_time"] == prior["trans_time"].max()].sort_values("trans_num").iloc[-1]
        secs = (t - last["trans_time"]).total_seconds()
        elapsed_h = max((t - prior["trans_time"].min()).total_seconds() / 3600, 1.0)
        usual = np.median(prior["distance_km"])
        out["secs_since_prev"] = secs
        out["burst_score"] = len(w1) / (n / elapsed_h)
        out["card_median_distance_km"] = usual
        out["distance_deviation_km"] = r["distance_km"] - usual
        gap = float(haversine_km(last["merch_lat"], last["merch_long"], r["merch_lat"], r["merch_long"]))
        out["implied_speed_kmh"] = gap / (secs / 3600)
    else:
        for k in ("secs_since_prev", "burst_score", "card_median_distance_km",
                  "distance_deviation_km", "implied_speed_kmh"):
            out[k] = nan
    return out


def assert_features_match(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert list(actual.columns) == list(expected.columns)
    for col in actual.columns:
        np.testing.assert_allclose(actual[col].to_numpy(float), expected[col].to_numpy(float),
                                   rtol=1e-7, atol=1e-9, equal_nan=True, err_msg=col)


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    """Three cards, ~45 rows each over 6 days, shuffled, with several same-second ties."""
    rng = np.random.default_rng(config.SEED)
    rows, num = [], 0
    base = pd.Timestamp("2020-01-01")
    for card in ("c1", "c2", "c3"):
        offsets = np.sort(rng.integers(0, 6 * 86_400, 45))
        offsets[10] = offsets[9]  # force same-second ties
        offsets[30] = offsets[29]
        for off in offsets:
            rows.append(_row(card, base + pd.Timedelta(seconds=int(off)), round(float(rng.uniform(1, 400)), 2),
                             rng.choice(["a", "b", "c"]), rng.choice(["m1", "m2", "m3", "m4"]),
                             float(rng.uniform(1, 120)), 40 + float(rng.uniform(-1, 1)),
                             -90 + float(rng.uniform(-1, 1)), f"t{num:04d}", int(rng.random() < 0.1)))
            num += 1
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=config.SEED).reset_index(drop=True)


# ---------------------------------------------------------------------------- hand example

def test_literal_hand_example():
    df = pd.DataFrame([
        _row("c", "2020-01-01 10:00:00", 10.0, "a", "m1", 5.0, 40.0, -90.0, "t1"),
        _row("c", "2020-01-01 10:30:00", 20.0, "a", "m2", 7.0, 41.0, -90.0, "t2"),
        _row("c", "2020-01-01 12:00:00", 60.0, "b", "m1", 9.0, 41.0, -90.0, "t3"),
    ])
    f = compute_features(df)
    first, second, third = f.iloc[0], f.iloc[1], f.iloc[2]

    assert first["card_txn_count"] == 0 and first["card_txn_24h"] == 0 and first["card_amt_24h"] == 0
    assert first["is_new_category"] == 1 and first["is_new_merchant"] == 1
    assert np.isnan(first[["card_amt_mean", "amt_zscore", "secs_since_prev", "burst_score",
                           "implied_speed_kmh"]]).all()

    # Row 2: one earlier row (amt 10, 30 min ago, 1 degree of latitude away).
    assert second["card_txn_count"] == 1
    assert second["card_amt_mean"] == pytest.approx(10.0)
    assert np.isnan(second["card_amt_std"]) and np.isnan(second["amt_zscore"])
    assert second["amt_over_card_median"] == pytest.approx(2.0)
    assert second["is_new_category"] == 0 and second["card_category_spend_share"] == pytest.approx(1.0)
    assert second["card_txn_1h"] == 1 and second["card_txn_24h"] == 1 and second["card_amt_24h"] == 10.0
    assert second["secs_since_prev"] == 1800
    assert second["burst_score"] == pytest.approx(1.0)  # elapsed 0.5h floored to 1h: rate 1/h, 1 in last hour
    assert second["card_median_distance_km"] == pytest.approx(5.0)
    assert second["distance_deviation_km"] == pytest.approx(2.0)
    assert second["implied_speed_kmh"] == pytest.approx(KM_PER_DEGREE / 0.5, rel=1e-4)
    assert second["is_new_merchant"] == 1

    # Row 3: earlier amounts 10 and 20.
    assert third["card_txn_count"] == 2
    assert third["card_amt_mean"] == pytest.approx(15.0)
    assert third["card_amt_std"] == pytest.approx(np.sqrt(50))
    assert third["amt_zscore"] == pytest.approx(45 / np.sqrt(50))
    assert third["amt_over_card_median"] == pytest.approx(4.0)
    assert third["is_new_category"] == 1 and third["card_category_spend_share"] == pytest.approx(0.0)
    assert third["card_txn_1h"] == 0 and third["card_txn_24h"] == 2 and third["card_amt_24h"] == 30.0
    assert third["secs_since_prev"] == 5400
    assert third["burst_score"] == pytest.approx(0.0)  # elapsed 2h, rate 1/h, none in the last hour
    assert third["card_median_distance_km"] == pytest.approx(6.0)
    assert third["distance_deviation_km"] == pytest.approx(3.0)
    assert third["implied_speed_kmh"] == pytest.approx(0.0, abs=1e-9)  # same merchant spot as row 2
    assert third["is_new_merchant"] == 0  # m1 was used by row 1


@pytest.mark.parametrize("time,expected", [("21:59:59", 0), ("22:00:00", 1), ("23:30:00", 1),
                                           ("00:00:00", 1), ("04:59:59", 1), ("05:00:00", 0)])
def test_is_night_boundaries(time, expected):
    df = pd.DataFrame([_row("c", f"2020-01-01 {time}", 5.0, "a", "m", 1.0, 40.0, -90.0, "t1")])
    assert compute_features(df)["is_night"].iloc[0] == expected


# ---------------------------------------------------------------------------- reference match

def test_vectorised_matches_slow_reference(synthetic):
    actual = compute_features(synthetic)
    expected = pd.DataFrame([reference_row(synthetic, i) for i in range(len(synthetic))])[list(ENGINEERED_FEATURES)]
    assert_features_match(actual, expected)


def test_same_second_rows_do_not_see_each_other(synthetic):
    f = compute_features(synthetic).assign(card=synthetic["cc_num"], t=synthetic["trans_time"])
    ties = f[f.duplicated(["card", "t"], keep=False)]
    assert len(ties) >= 6
    for _, grp in ties.groupby(["card", "t"]):
        assert grp["card_txn_count"].nunique() == 1
        assert grp["card_amt_mean"].nunique(dropna=False) == 1


# ---------------------------------------------------------------------------- no look-ahead

def _by_id(df, feats):
    return feats.set_axis(df["trans_num"]).sort_index()


def test_dropping_later_rows_changes_nothing(synthetic):
    full = _by_id(synthetic, compute_features(synthetic))
    cutoff = synthetic["trans_time"].quantile(0.5)
    early = synthetic[synthetic["trans_time"] <= cutoff].reset_index(drop=True)
    truncated = _by_id(early, compute_features(early))
    assert 0 < len(early) < len(synthetic)
    assert_features_match(truncated, full.loc[truncated.index])


def test_corrupting_later_rows_changes_nothing(synthetic):
    cutoff = synthetic["trans_time"].quantile(0.5)
    wrecked = synthetic.copy()
    later = wrecked["trans_time"] > cutoff
    wrecked.loc[later, "amt"] *= 1000
    wrecked.loc[later, ["category", "merchant"]] = "zzz"
    wrecked.loc[later, ["distance_km", "merch_lat", "merch_long"]] = [999.0, 0.0, 0.0]
    wrecked.loc[later, "is_fraud"] = 1 - wrecked.loc[later, "is_fraud"]
    orig = _by_id(synthetic, compute_features(synthetic))
    new = _by_id(wrecked, compute_features(wrecked))
    keep = synthetic.loc[~later.to_numpy(), "trans_num"]
    assert_features_match(new.loc[keep], orig.loc[keep])
    assert not np.allclose(new.loc[synthetic.loc[later.to_numpy(), "trans_num"], "card_amt_mean"].to_numpy(float),
                           orig.loc[synthetic.loc[later.to_numpy(), "trans_num"], "card_amt_mean"].to_numpy(float),
                           equal_nan=True)  # sanity: the corruption does reach the rows that can see it


def test_row_order_and_labels_do_not_matter(synthetic):
    base = _by_id(synthetic, compute_features(synthetic))
    shuffled = synthetic.sample(frac=1, random_state=7).reset_index(drop=True)
    assert_features_match(_by_id(shuffled, compute_features(shuffled)), base)
    flipped = synthetic.assign(is_fraud=1 - synthetic["is_fraud"])
    assert_features_match(_by_id(flipped, compute_features(flipped)), base)


def test_cards_are_independent(synthetic):
    base = _by_id(synthetic, compute_features(synthetic))
    one = synthetic[synthetic["cc_num"] == "c2"].reset_index(drop=True)
    alone = _by_id(one, compute_features(one))
    assert_features_match(alone, base.loc[alone.index])


def test_requires_default_index(synthetic):
    with pytest.raises(ValueError, match="RangeIndex"):
        compute_features(synthetic.set_axis(np.arange(len(synthetic)) + 5))


# ---------------------------------------------------------------------------- real data

_SPLITS = ("train", "val", "test")
_REAL_READY = all(features_path(s).exists() for s in _SPLITS) and all(
    (config.PROCESSED_DIR / f"sparkov_{s}.parquet").exists() for s in _SPLITS)


@pytest.fixture(scope="module")
def real_cards():
    """Rows of 3 real cards across all splits (raw inputs) and the saved features for them."""
    saved = {s: pd.read_parquet(features_path(s)) for s in _SPLITS}
    cards = sorted(saved["test"]["cc_num"].unique())[:: 300][:3]
    cols = list(INPUT_COLUMNS)
    raw = {s: pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=cols) for s in _SPLITS}
    raw = {s: d[d["cc_num"].isin(cards)].reset_index(drop=True) for s, d in raw.items()}
    saved = {s: d[d["cc_num"].isin(cards)].set_index("trans_num") for s, d in saved.items()}
    return cards, raw, saved


@pytest.mark.skipif(not _REAL_READY, reason="run python -m src.run_features first")
def test_real_cards_match_saved_features(real_cards):
    _, raw, saved = real_cards
    full = pd.concat(raw.values(), ignore_index=True)
    recomputed = _by_id(full, compute_features(full))
    for split in _SPLITS:
        ids = saved[split].index
        assert_features_match(recomputed.loc[ids], saved[split][list(ENGINEERED_FEATURES)])


@pytest.mark.skipif(not _REAL_READY, reason="run python -m src.run_features first")
def test_real_train_features_unchanged_by_later_splits(real_cards):
    """Computing from train rows alone gives the same train features as the full three-split build."""
    _, raw, saved = real_cards
    train_only = _by_id(raw["train"], compute_features(raw["train"]))
    assert_features_match(train_only.loc[saved["train"].index], saved["train"][list(ENGINEERED_FEATURES)])


@pytest.mark.skipif(not _REAL_READY, reason="run python -m src.run_features first")
def test_real_rows_match_slow_reference(real_cards):
    _, raw, saved = real_cards
    full = pd.concat(raw.values(), ignore_index=True)
    one = full[full["cc_num"] == full["cc_num"].iloc[0]].reset_index(drop=True)
    sample = np.random.default_rng(config.SEED).choice(len(one), size=40, replace=False)
    expected = pd.DataFrame([reference_row(one, int(i)) for i in sample])[list(ENGINEERED_FEATURES)]
    ids = one.loc[sample, "trans_num"]
    actual = pd.concat([saved[s] for s in _SPLITS]).loc[ids, list(ENGINEERED_FEATURES)]
    assert_features_match(actual.reset_index(drop=True), expected)


@pytest.mark.skipif(not _REAL_READY, reason="run python -m src.run_features first")
def test_saved_features_are_complete_and_finite():
    for split in _SPLITS:
        df = pd.read_parquet(features_path(split))
        assert list(df["trans_time"]) == sorted(df["trans_time"])
        floats = df[list(ENGINEERED_FEATURES)].select_dtypes("float").to_numpy()
        assert not np.isinf(floats).any()
        assert (df["card_txn_count"] >= 0).all()
