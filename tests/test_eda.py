"""Tests for the EDA tables in src.evaluation.eda, on small frames with known answers."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.evaluation import eda  # noqa: E402


@pytest.fixture
def frame():
    """Card A: 4 genuine then 2 fraud at 23:00. Card B: 2 fraud only, at 01:00."""
    times = pd.to_datetime([
        "2019-01-01 10:00", "2019-01-02 10:00", "2019-01-03 10:00", "2019-01-04 10:00",
        "2019-01-05 23:00", "2019-01-06 23:30", "2019-01-07 01:00", "2019-01-07 01:30",
    ])
    return pd.DataFrame({
        "trans_time": times,
        "cc_num": ["A"] * 6 + ["B"] * 2,
        "is_fraud": [0, 0, 0, 0, 1, 1, 1, 1],
        "amt": [10.0, 20.0, 30.0, 40.0, 900.0, 950.0, 800.0, 1200.0],
        "hour": times.hour,
        "category": ["home"] * 4 + ["shopping_net"] * 4,
        "distance_km": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    })


def test_class_counts(frame):
    t = eda.class_counts_table(frame)
    assert t["count"].tolist() == [4, 4]
    assert t["share"].sum() == pytest.approx(1.0)


def test_hourly_rate(frame):
    t = eda.hourly_rate_table(frame).set_index("hour")
    assert t.loc[10, "fraud_rate"] == 0
    assert t.loc[23, "fraud"] == 2 and t.loc[1, "fraud_rate"] == 1


def test_category_rate_sorted(frame):
    t = eda.category_rate_table(frame)
    assert t["category"].tolist() == ["shopping_net", "home"]


def test_card_activity_and_only_fraud_group(frame):
    cards = eda.card_activity_table(frame).set_index("cc_num")
    assert cards.loc["A", "transactions"] == 6 and cards.loc["B", "fraud"] == 2
    summary = eda.card_activity_summary(cards.reset_index()).set_index("group")
    assert summary.loc["cards with only fraud", "count"] == 1
    assert summary.loc["cards with only fraud", "total_fraud"] == 2


def test_history_position_counts_only_earlier_rows(frame):
    # Shuffle row order: positions must still follow time within each card.
    t = eda.history_position_table(frame.sample(frac=1, random_state=42)).set_index("prior_card_transactions")
    # A's 6th row (a fraud) is the only one with 5 earlier rows of its card; the other 7 have 0-4.
    assert t.loc["[0.0, 5.0)", "transactions"] == 7
    assert t.loc["[5.0, 10.0)", "transactions"] == 1
    assert t.loc["[5.0, 10.0)", "fraud"] == 1


def test_fraud_bursts(frame):
    b = eda.fraud_burst_table(frame).set_index("cc_num")
    assert b.loc["A", "span_hours"] == pytest.approx(24.5)
    assert b.loc["B", "fraud"] == 2


def test_weekly_full_week_flag(frame):
    t = eda.weekly_fraud_table(frame)
    assert t["fraud"].sum() == 4
    assert t["full_week"].tolist() == [False, False]


def test_build_all_produces_seven_figures(frame):
    tables, figures = eda.build_all(frame)
    assert len(figures) == 7
    assert "eda_fraud_rate_by_card_history" in tables
    plt.close("all")
