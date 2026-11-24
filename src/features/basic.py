"""Basic feature sets for the P1 baselines (no behavioural or graph features)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

SPARKOV_CATEGORIES: tuple[str, ...] = (
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness",
    "home", "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel",
)
# amount, hour, day, category (one-hot), age, gender, distance, city_pop
SPARKOV_BASIC: tuple[str, ...] = (
    "amt", "hour", "day_of_week", "age", "is_male", "distance_km", "city_pop",
    *(f"cat_{c}" for c in SPARKOV_CATEGORIES),
)
ULB_BASIC: tuple[str, ...] = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")

FEATURES = {"sparkov": SPARKOV_BASIC, "ulb": ULB_BASIC}
TARGETS = {"sparkov": "is_fraud", "ulb": "Class"}


@dataclass(frozen=True)
class XY:
    """Feature matrix and labels for one split."""

    X: np.ndarray
    y: np.ndarray


def load_xy(dataset: str, split: str) -> XY:
    """Load basic features and labels for ``dataset`` ('sparkov' or 'ulb') and ``split``."""
    cols = list(FEATURES[dataset])
    target = TARGETS[dataset]
    df = pd.read_parquet(config.PROCESSED_DIR / f"{dataset}_{split}.parquet", columns=[*cols, target])
    return XY(X=df[cols].to_numpy(dtype=np.float64), y=df[target].to_numpy(dtype=np.int8))
