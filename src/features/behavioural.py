"""Behavioural features: how this transaction compares with the card's own earlier spending."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.common import CARD, History

BEHAVIOURAL_FEATURES: tuple[str, ...] = (
    "card_amt_mean",
    "card_amt_std",
    "amt_zscore",
    "amt_over_card_median",
    "is_new_category",
    "card_category_spend_share",
    "card_txn_count",
)
MIN_STD = 1e-9


def behavioural_features(h: History) -> pd.DataFrame:
    """Compute behavioural features from the card's strictly earlier transactions.

    - ``card_amt_mean`` / ``card_amt_std``: running mean and sample std (ddof=1, needs >= 2 earlier rows).
    - ``amt_zscore``: (amt - mean) / std; NaN if std is undefined or ~0.
    - ``amt_over_card_median``: amt divided by the running median amount.
    - ``is_new_category``: 1 if the card never bought in this category before (also 1 for a card's first row).
    - ``card_category_spend_share``: earlier spend in this category / earlier total spend (NaN with no history).
    - ``card_txn_count``: number of earlier transactions of the card.
    """
    d = h.df
    amt = d["amt"].to_numpy("float64")
    mean = h.prior_stat(amt, "mean")
    std = h.prior_stat(amt, "std")
    median = h.prior_stat(amt, "median")

    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > MIN_STD, (amt - mean) / std, np.nan)
        ratio = np.where(median > 0, amt / median, np.nan)

    cat_keys = [CARD, "category"]
    n_same_cat = h.group_prior_count(cat_keys)
    cat_spend = h.group_prior_sum(cat_keys, amt)
    total_spend = h.group_prior_sum([CARD], amt)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total_spend > 0, cat_spend / total_spend, np.nan)

    return pd.DataFrame({
        "card_amt_mean": mean,
        "card_amt_std": std,
        "amt_zscore": z,
        "amt_over_card_median": ratio,
        "is_new_category": (n_same_cat == 0).astype("int8"),
        "card_category_spend_share": share,
        "card_txn_count": h.n_prior.astype("int32"),
    })
