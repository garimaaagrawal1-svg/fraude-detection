"""Location features: distance habits of the card and travel plausibility between transactions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.preprocess import haversine_km
from src.features.common import CARD, History

# distance_km (customer home to merchant) is a row-level basic feature and is not repeated here.
LOCATION_FEATURES: tuple[str, ...] = (
    "card_median_distance_km",
    "distance_deviation_km",
    "implied_speed_kmh",
    "is_new_merchant",
)


def location_features(h: History) -> pd.DataFrame:
    """Compute location features from the card's strictly earlier transactions.

    - ``card_median_distance_km``: running median of ``distance_km`` over earlier transactions.
    - ``distance_deviation_km``: ``distance_km`` minus that median (signed).
    - ``implied_speed_kmh``: haversine distance between the previous and the current merchant location
      divided by the time between them (whole seconds, so at least 1 s); NaN for a card's first row.
    - ``is_new_merchant``: 1 if the card never bought at this merchant before (also 1 for a first row).
    """
    d = h.df
    dist = d["distance_km"].to_numpy("float64")
    usual = h.prior_stat(dist, "median")

    prev_lat = h.at_previous(d["merch_lat"])
    prev_lon = h.at_previous(d["merch_long"])
    prev_t = h.at_previous(h.t)
    hours = (h.t - prev_t) / 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_km = haversine_km(prev_lat, prev_lon, d["merch_lat"], d["merch_long"])
        speed = gap_km / hours

    n_same_merchant = h.group_prior_count([CARD, "merchant"])
    return pd.DataFrame({
        "card_median_distance_km": usual,
        "distance_deviation_km": dist - usual,
        "implied_speed_kmh": speed,
        "is_new_merchant": (n_same_merchant == 0).astype("int8"),
    })
