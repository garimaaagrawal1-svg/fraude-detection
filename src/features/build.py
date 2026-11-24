"""Combine behavioural, temporal and location features and write ``features_{split}.parquet``.

The three Sparkov splits are concatenated and processed in a single chronological pass, so each
row's history comes from the same card's strictly earlier transactions, including those that fall in
earlier splits. No feature reads the label.
"""

from __future__ import annotations

import logging

import pandas as pd

from src import config
from src.features.basic import SPARKOV_BASIC
from src.features.behavioural import BEHAVIOURAL_FEATURES, behavioural_features
from src.features.common import build_history
from src.features.location import LOCATION_FEATURES, location_features
from src.features.temporal import TEMPORAL_FEATURES, temporal_features

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
ENGINEERED_FEATURES: tuple[str, ...] = (*BEHAVIOURAL_FEATURES, *TEMPORAL_FEATURES, *LOCATION_FEATURES)
ALL_FEATURES: tuple[str, ...] = (*SPARKOV_BASIC, *ENGINEERED_FEATURES)
ID_COLUMNS: tuple[str, ...] = ("trans_num", "cc_num", "trans_time", "is_fraud")
# Columns the engineered features read (basic features and ids are copied through).
INPUT_COLUMNS: tuple[str, ...] = (
    "cc_num", "trans_time", "trans_num", "amt", "category", "merchant",
    "distance_km", "merch_lat", "merch_long",
)


def features_path(split: str):
    """Path of ``data/processed/features_<split>.parquet``."""
    return config.PROCESSED_DIR / f"features_{split}.parquet"


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features for every row of ``df`` (default RangeIndex), in ``df``'s row order.

    Needs the columns in ``INPUT_COLUMNS``. Each feature uses only strictly earlier rows of the
    same card, so the result for a row never changes when later rows are added, edited or removed.
    """
    h = build_history(df[list(INPUT_COLUMNS)])
    feats = pd.concat([behavioural_features(h), temporal_features(h), location_features(h)], axis=1)
    return h.to_original(feats)[list(ENGINEERED_FEATURES)]


def build_all() -> dict[str, pd.DataFrame]:
    """Compute features over train+val+test together and write one Parquet file per split."""
    cols = sorted({*INPUT_COLUMNS, *SPARKOV_BASIC, *ID_COLUMNS})
    frames = [pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=cols).assign(split=s)
              for s in SPLITS]
    full = pd.concat(frames, ignore_index=True)
    logger.info("Computing engineered features over %d rows, %d cards", len(full), full["cc_num"].nunique())
    feats = compute_features(full)
    out = pd.concat([full[[*ID_COLUMNS, *SPARKOV_BASIC, "split"]], feats], axis=1)

    result = {}
    for split in SPLITS:
        part = out[out["split"] == split].drop(columns="split").reset_index(drop=True)
        part.to_parquet(features_path(split), index=False)
        logger.info("Wrote %s (%d rows, %d columns)", features_path(split).name, len(part), part.shape[1])
        result[split] = part
    return result
