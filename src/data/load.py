"""Raw loaders for Sparkov and ULB with explicit dtypes.

Loading only: no feature engineering, no fitting. Rows come back sorted by time.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Sparkov column names
TIME_COLUMN = "trans_time"
TARGET = "is_fraud"
CARD_ID = "cc_num"
TXN_ID = "trans_num"

# ULB column names
ULB_TIME = "Time"
ULB_TARGET = "Class"
ULB_ROW_ID = "row_id"

SPARKOV_DTYPES: dict[str, str] = {
    "cc_num": "string",
    "merchant": "string",
    "category": "category",
    "amt": "float64",
    "first": "string",
    "last": "string",
    "gender": "category",
    "street": "string",
    "city": "string",
    "state": "category",
    "zip": "string",
    "lat": "float64",
    "long": "float64",
    "city_pop": "int64",
    "job": "string",
    "dob": "string",
    "trans_num": "string",
    "unix_time": "int64",
    "merch_lat": "float64",
    "merch_long": "float64",
    "is_fraud": "int8",
}

ULB_DTYPES: dict[str, str] = {
    "Time": "float64",
    **{f"V{i}": "float64" for i in range(1, 29)},
    "Amount": "float64",
    "Class": "int8",
}


def load_sparkov(path: Path) -> pd.DataFrame:
    """Read a Sparkov CSV with explicit dtypes, parse timestamps and sort by time.

    ``trans_date_trans_time`` is parsed into ``trans_time`` and ``dob`` into a datetime. The CSV's
    unnamed index column is not read. Rows are sorted by (trans_time, trans_num) for a stable order.
    """
    logger.info("Reading %s", path)
    df = pd.read_csv(
        path,
        usecols=["trans_date_trans_time", *SPARKOV_DTYPES],
        dtype=SPARKOV_DTYPES,
    )
    df = df.rename(columns={"trans_date_trans_time": TIME_COLUMN})
    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], format="%Y-%m-%d %H:%M:%S")
    df["dob"] = pd.to_datetime(df["dob"], format="%Y-%m-%d")
    df = df.sort_values([TIME_COLUMN, TXN_ID], kind="stable").reset_index(drop=True)
    logger.info("Loaded %d rows from %s", len(df), path.name)
    return df


def load_ulb(path: Path) -> pd.DataFrame:
    """Read the ULB CSV with explicit dtypes, add ``row_id`` (original row number), sort by Time."""
    logger.info("Reading %s", path)
    df = pd.read_csv(path, dtype=ULB_DTYPES)
    df.insert(0, ULB_ROW_ID, pd.RangeIndex(len(df), dtype="int64"))
    df = df.sort_values([ULB_TIME, ULB_ROW_ID], kind="stable").reset_index(drop=True)
    logger.info("Loaded %d rows from %s (%d exact duplicate rows)", len(df), path.name,
                int(df.drop(columns=ULB_ROW_ID).duplicated().sum()))
    return df
