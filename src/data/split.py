"""Splits. Sparkov: time-based (no shuffling). ULB: stratified 70/15/15 (IEEE baseline setup)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED
from src.data.load import TIME_COLUMN, ULB_TARGET

logger = logging.getLogger(__name__)

VAL_FRAC = 0.15


@dataclass(frozen=True)
class Splits:
    """Train, validation and test frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def items(self) -> list[tuple[str, pd.DataFrame]]:
        """Return (name, frame) pairs in train, val, test order."""
        return [("train", self.train), ("val", self.val), ("test", self.test)]


def validation_cutoff(times: pd.Series, val_frac: float = VAL_FRAC) -> pd.Timestamp:
    """Timestamp where the last ``val_frac`` of the period spanned by ``times`` begins."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    start, end = times.min(), times.max()
    return start + (end - start) * (1.0 - val_frac)


def sparkov_time_split(train_full: pd.DataFrame, test: pd.DataFrame, val_frac: float = VAL_FRAC) -> Splits:
    """Validation = last ``val_frac`` of the fraudTrain time span; test = fraudTest as is.

    Raises:
        ValueError: if the test period does not start strictly after the training period ends.
    """
    if test[TIME_COLUMN].min() <= train_full[TIME_COLUMN].max():
        raise ValueError("Test period overlaps the training period; refusing to split.")
    cutoff = validation_cutoff(train_full[TIME_COLUMN], val_frac)
    is_val = train_full[TIME_COLUMN] >= cutoff
    train = train_full.loc[~is_val].reset_index(drop=True)
    val = train_full.loc[is_val].reset_index(drop=True)
    logger.info("Sparkov validation cutoff %s: train=%d val=%d test=%d", cutoff, len(train), len(val), len(test))
    return Splits(train=train, val=val, test=test.reset_index(drop=True))


def ulb_stratified_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
                         seed: int = SEED) -> Splits:
    """Stratified train/val/test split on ``Class`` (default 70/15/15), seeded."""
    train_val, test = train_test_split(df, test_size=test_frac, stratify=df[ULB_TARGET], random_state=seed)
    train, val = train_test_split(train_val, test_size=val_frac / (1.0 - test_frac),
                                  stratify=train_val[ULB_TARGET], random_state=seed)
    logger.info("ULB stratified split: train=%d val=%d test=%d", len(train), len(val), len(test))
    return Splits(*(s.sort_index().reset_index(drop=True) for s in (train, val, test)))
