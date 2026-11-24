"""Time-based train / validation / test split for Sparkov.

Train and test come from the original files (earlier vs later period). Validation is the last
``val_frac`` of the training *period* (by time span, not by row count). Nothing is shuffled.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.data.load import CARD_ID, TARGET, TIME_COLUMN

logger = logging.getLogger(__name__)

VAL_FRAC = 0.15


@dataclass(frozen=True)
class Splits:
    """Chronologically ordered splits: train < val < test in time."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def items(self) -> list[tuple[str, pd.DataFrame]]:
        """Return (name, frame) pairs in time order."""
        return [("train", self.train), ("val", self.val), ("test", self.test)]


def validation_cutoff(times: pd.Series, val_frac: float = VAL_FRAC) -> pd.Timestamp:
    """Timestamp where the last ``val_frac`` of the period spanned by ``times`` begins."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    start, end = times.min(), times.max()
    return start + (end - start) * (1.0 - val_frac)


def time_split(train_full: pd.DataFrame, test: pd.DataFrame, val_frac: float = VAL_FRAC) -> Splits:
    """Split the earlier-period frame into train/val by time and keep ``test`` as is.

    Raises:
        ValueError: if the test period does not start strictly after the training period ends.
    """
    if test[TIME_COLUMN].min() <= train_full[TIME_COLUMN].max():
        raise ValueError("Test period overlaps the training period; refusing to split.")
    cutoff = validation_cutoff(train_full[TIME_COLUMN], val_frac)
    is_val = train_full[TIME_COLUMN] >= cutoff
    train = train_full.loc[~is_val].reset_index(drop=True)
    val = train_full.loc[is_val].reset_index(drop=True)
    logger.info("Validation cutoff %s: train=%d, val=%d, test=%d", cutoff, len(train), len(val), len(test))
    return Splits(train=train, val=val, test=test.reset_index(drop=True))


def split_summary(splits: Splits) -> pd.DataFrame:
    """One row per split: size, fraud count and rate, time range and number of cards."""
    rows = []
    for name, df in splits.items():
        rows.append(
            {
                "split": name,
                "rows": len(df),
                "fraud": int(df[TARGET].sum()),
                "fraud_rate": float(df[TARGET].mean()),
                "start": df[TIME_COLUMN].min(),
                "end": df[TIME_COLUMN].max(),
                "cards": df[CARD_ID].nunique(),
            }
        )
    return pd.DataFrame(rows)
