"""Temporal features: recent activity of the card and timing of this transaction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.common import TIME, History

TEMPORAL_FEATURES: tuple[str, ...] = (
    "card_txn_1h",
    "card_txn_24h",
    "card_amt_24h",
    "secs_since_prev",
    "is_night",
    "burst_score",
)
NIGHT_START_HOUR = 22
NIGHT_END_HOUR = 5
MIN_ELAPSED_HOURS = 1.0


def temporal_features(h: History) -> pd.DataFrame:
    """Compute temporal features from the card's strictly earlier transactions.

    - ``card_txn_1h`` / ``card_txn_24h``: earlier transactions in ``[t - 1h, t)`` and ``[t - 24h, t)``.
    - ``card_amt_24h``: total amount of the 24h window.
    - ``secs_since_prev``: seconds since the card's previous transaction (NaN for its first).
    - ``is_night``: 1 when the hour is 22:00-04:59 (22:00 to 05:00).
    - ``burst_score``: ``card_txn_1h`` divided by the card's average hourly rate so far, where the rate is
      earlier transactions / hours since the card's first transaction (elapsed time floored at 1 hour).
      NaN for a card's first row; 1 means a normal hour, higher means a burst.
    """
    d = h.df
    amt = d["amt"].to_numpy("float64")
    n_1h = h.count_in_window(3600)
    n_24h = h.count_in_window(86_400)
    amt_24h = h.sum_in_window(amt, 86_400)

    prev_t = h.at_previous(h.t)
    secs = h.t - prev_t

    hour = d[TIME].dt.hour.to_numpy()
    is_night = ((hour >= NIGHT_START_HOUR) | (hour < NIGHT_END_HOUR)).astype("int8")

    first_t = h.at_previous(h.t[h.start])
    elapsed_h = np.maximum((h.t - first_t) / 3600.0, MIN_ELAPSED_HOURS)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = h.n_prior / elapsed_h
        burst = np.where(h.n_prior > 0, n_1h / rate, np.nan)

    return pd.DataFrame({
        "card_txn_1h": n_1h.astype("int32"),
        "card_txn_24h": n_24h.astype("int32"),
        "card_amt_24h": amt_24h,
        "secs_since_prev": secs,
        "is_night": is_night,
        "burst_score": burst,
    })
