"""Load and clean the Sparkov raw CSVs.

Cleaning only: no features, no fitting. PII (first, last, street) is dropped here so it can
never reach a feature. ``unix_time`` is dropped because it is offset by years from
``trans_date_trans_time`` in the source data; the parsed ``trans_time`` is the single time column.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PII_COLUMNS: tuple[str, ...] = ("first", "last", "street")
DROP_COLUMNS: tuple[str, ...] = ("Unnamed: 0", "unix_time", *PII_COLUMNS)
TIME_COLUMN = "trans_time"
TARGET = "is_fraud"
CARD_ID = "cc_num"
TXN_ID = "trans_num"

_CATEGORICAL = ("merchant", "category", "gender", "city", "state", "job")


def clean_sparkov(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of a raw Sparkov frame, sorted by transaction time.

    Drops PII and redundant columns, parses timestamps, strips the synthetic ``fraud_`` prefix
    from merchant names, stores ids as strings and sorts by (trans_time, trans_num).
    """
    out = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    out = out.rename(columns={"trans_date_trans_time": TIME_COLUMN})
    out[TIME_COLUMN] = pd.to_datetime(out[TIME_COLUMN], format="%Y-%m-%d %H:%M:%S")
    out["dob"] = pd.to_datetime(out["dob"], format="%Y-%m-%d")
    out[CARD_ID] = out[CARD_ID].astype(str)
    out[TXN_ID] = out[TXN_ID].astype(str)
    out["zip"] = out["zip"].astype(str).str.zfill(5)
    out["merchant"] = out["merchant"].astype(str).str.removeprefix("fraud_")
    for col in _CATEGORICAL:
        out[col] = out[col].astype("category")
    out[TARGET] = out[TARGET].astype("int8")
    out = out.sort_values([TIME_COLUMN, TXN_ID], kind="stable").reset_index(drop=True)
    return out


def load_sparkov(path: Path) -> pd.DataFrame:
    """Read a Sparkov CSV from ``path`` and return it cleaned (see :func:`clean_sparkov`)."""
    logger.info("Reading %s", path)
    df = pd.read_csv(path)
    out = clean_sparkov(df)
    logger.info("Loaded %d rows, %d columns from %s", len(out), out.shape[1], path.name)
    return out
