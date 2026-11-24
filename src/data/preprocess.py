"""Sparkov preprocessing: PII removal, derived features, encoders and scalers.

Stateless steps (:func:`clean_sparkov`, :func:`add_derived_features`) are applied to every split.
Stateful steps (one-hot encoder, scaler) are fit on train only by :func:`fit_sparkov_transformers`
and applied with :func:`transform_sparkov`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.load import TIME_COLUMN

logger = logging.getLogger(__name__)

PII_COLUMNS: tuple[str, ...] = ("first", "last", "street")
ID_COLUMNS: tuple[str, ...] = ("cc_num", "merchant", "trans_num")
# unix_time is offset by years from trans_date_trans_time in the source data; trans_time replaces it.
DROPPED_COLUMNS: tuple[str, ...] = (*PII_COLUMNS, "unix_time")

DERIVED_FEATURES: tuple[str, ...] = ("hour", "day_of_week", "month", "age", "log_amt", "distance_km")
NUMERIC_FEATURES: tuple[str, ...] = ("amt", "city_pop", *DERIVED_FEATURES)
SCALED_SUFFIX = "_scaled"
CATEGORY_PREFIX = "cat_"

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km between points given in decimal degrees (vectorised)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype="float64")) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def clean_sparkov(df: pd.DataFrame) -> pd.DataFrame:
    """Drop PII and ``unix_time``, and strip the synthetic ``fraud_`` prefix from merchant ids."""
    out = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])
    out["merchant"] = out["merchant"].str.removeprefix("fraud_")
    return out


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add row-level features that need no fitting: time parts, age, log amount, distance, is_male."""
    out = df.copy()
    t = out[TIME_COLUMN]
    out["hour"] = t.dt.hour.astype("int8")
    out["day_of_week"] = t.dt.day_of_week.astype("int8")
    out["month"] = t.dt.month.astype("int8")
    out["age"] = ((t - out["dob"]).dt.days / 365.25).astype("float64")
    out["log_amt"] = np.log1p(out["amt"])
    out["distance_km"] = haversine_km(out["lat"], out["long"], out["merch_lat"], out["merch_long"])
    out["is_male"] = (out["gender"] == "M").astype("int8")
    return out


@dataclass
class SparkovTransformers:
    """Transformers fit on the Sparkov training split only."""

    category_encoder: OneHotEncoder
    scaler: StandardScaler
    train_rows: int


def fit_sparkov_transformers(train: pd.DataFrame) -> SparkovTransformers:
    """Fit the category one-hot encoder and the numeric scaler on the training split."""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.int8)
    encoder.fit(train[["category"]].astype(str))
    scaler = StandardScaler().fit(train[list(NUMERIC_FEATURES)])
    logger.info("Fit encoder (%d categories) and scaler on %d train rows",
                len(encoder.categories_[0]), len(train))
    return SparkovTransformers(category_encoder=encoder, scaler=scaler, train_rows=len(train))


def transform_sparkov(df: pd.DataFrame, tf: SparkovTransformers) -> pd.DataFrame:
    """Append one-hot ``cat_*`` columns and ``*_scaled`` numeric columns. Raw ``category`` is kept."""
    cats = tf.category_encoder.transform(df[["category"]].astype(str))
    cat_names = [f"{CATEGORY_PREFIX}{c}" for c in tf.category_encoder.categories_[0]]
    scaled = tf.scaler.transform(df[list(NUMERIC_FEATURES)])
    scaled_names = [f"{c}{SCALED_SUFFIX}" for c in NUMERIC_FEATURES]
    extra = pd.concat(
        [pd.DataFrame(cats, columns=cat_names, index=df.index),
         pd.DataFrame(scaled, columns=scaled_names, index=df.index)],
        axis=1,
    )
    return pd.concat([df, extra], axis=1)


def preprocess_sparkov(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the stateless steps: :func:`clean_sparkov` then :func:`add_derived_features`."""
    return add_derived_features(clean_sparkov(df))


# ULB: V1..V28 are already PCA components; only Time and Amount are scaled.
ULB_SCALED_FEATURES: tuple[str, ...] = ("Time", "Amount")


def fit_ulb_scaler(train: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on ULB ``Time`` and ``Amount`` using the training split only."""
    scaler = StandardScaler().fit(train[list(ULB_SCALED_FEATURES)])
    logger.info("Fit ULB scaler on %d train rows", len(train))
    return scaler


def transform_ulb(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Append ``Time_scaled`` and ``Amount_scaled`` columns."""
    out = df.copy()
    scaled = scaler.transform(df[list(ULB_SCALED_FEATURES)])
    for i, col in enumerate(ULB_SCALED_FEATURES):
        out[f"{col}{SCALED_SUFFIX}"] = scaled[:, i]
    return out
