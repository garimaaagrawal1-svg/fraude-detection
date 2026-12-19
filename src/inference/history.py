"""Transaction normalisation and the small per-card history store used at inference time."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import haversine_km

logger = logging.getLogger(__name__)

REQUIRED_FIELDS: tuple[str, ...] = ("cc_num", "trans_time", "merchant", "category", "amt", "merch_lat", "merch_long", "city_pop")
# columns of a history row that the feature code reads (the input columns of src.features.build)
HISTORY_COLUMNS: tuple[str, ...] = ("cc_num", "trans_time", "trans_num", "amt", "category", "merchant", "distance_km", "merch_lat", "merch_long")
DAYS_PER_YEAR = 365.25


def _timestamp(value) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"trans_time is not a valid time: {value!r}") from error
    if pd.isna(ts):
        raise ValueError("trans_time is missing or not a valid time")
    return ts.tz_localize(None).floor("s") if ts.tzinfo else ts.floor("s")


def normalise_transaction(tx: dict) -> dict:
    """Validate a raw transaction and fill in the derived fields the models use.

    Required: ``cc_num, trans_time, merchant, category, amt, merch_lat, merch_long, city_pop``, plus the cardholder's age
    (``age`` in years at the transaction, or ``dob``), the gender (``is_male`` 0/1, or ``gender`` "M"/"F") and the customer-to-merchant
    distance (``distance_km``, or the home ``lat``/``long``). ``trans_time`` is floored to whole seconds; ``trans_num`` is optional.
    Extra keys are ignored. No names, addresses or other personal fields are read.

    Raises:
        ValueError: for a missing field, a non-finite or negative amount, or an invalid time.
    """
    missing = [f for f in REQUIRED_FIELDS if tx.get(f) is None]
    if missing:
        raise ValueError(f"transaction is missing fields: {missing}")
    t = _timestamp(tx["trans_time"])
    amt = float(tx["amt"])
    if not np.isfinite(amt) or amt < 0:
        raise ValueError(f"amt must be a finite, non-negative number, got {tx['amt']!r}")
    out = {"cc_num": str(tx["cc_num"]), "trans_time": t, "merchant": str(tx["merchant"]), "category": str(tx["category"]), "amt": amt,
           "merch_lat": float(tx["merch_lat"]), "merch_long": float(tx["merch_long"]), "city_pop": float(tx["city_pop"]),
           "trans_num": str(tx.get("trans_num") or "incoming")}
    if tx.get("age") is not None:
        out["age"] = float(tx["age"])
    elif tx.get("dob") is not None:
        out["age"] = float((t - pd.Timestamp(tx["dob"])).days / DAYS_PER_YEAR)
    else:
        raise ValueError("transaction needs 'age' or 'dob'")
    if tx.get("is_male") is not None:
        out["is_male"] = float(tx["is_male"])
    elif tx.get("gender") is not None:
        out["is_male"] = float(str(tx["gender"]).upper() == "M")
    else:
        raise ValueError("transaction needs 'is_male' or 'gender'")
    if tx.get("distance_km") is not None:
        out["distance_km"] = float(tx["distance_km"])
    elif tx.get("lat") is not None and tx.get("long") is not None:
        out["distance_km"] = float(haversine_km(tx["lat"], tx["long"], out["merch_lat"], out["merch_long"]))
    else:
        raise ValueError("transaction needs 'distance_km' or the home 'lat' and 'long'")
    return out


def normalise_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Check and clean a frame of earlier transactions: the ``HISTORY_COLUMNS``, sorted by time.

    ``distance_km`` must be present (history rows are not given home coordinates). A missing ``trans_num`` is filled with a unique id.
    """
    if rows is None or len(rows) == 0:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in HISTORY_COLUMNS}).astype({"trans_time": "datetime64[ns]"})
    missing = [c for c in HISTORY_COLUMNS if c != "trans_num" and c not in rows.columns]
    if missing:
        raise ValueError(f"history is missing columns: {missing}")
    h = rows.copy()
    if "trans_num" not in h.columns:
        h["trans_num"] = [f"history-{i}" for i in range(len(h))]
    h = h[list(HISTORY_COLUMNS)]
    h["trans_time"] = pd.to_datetime(h["trans_time"]).dt.floor("s").astype("datetime64[ns]")
    for col in ("cc_num", "category", "merchant", "trans_num"):
        h[col] = h[col].astype(str)
    for col in ("amt", "distance_km", "merch_lat", "merch_long"):
        h[col] = h[col].astype("float64")
    return h.sort_values(["trans_time", "trans_num"], kind="stable").reset_index(drop=True)


class HistoryStore:
    """In-memory store of earlier transactions, grouped by card.

    Args:
        rows: transactions with the ``HISTORY_COLUMNS`` (other columns are ignored).
    """

    def __init__(self, rows: pd.DataFrame | None = None) -> None:
        self._cards: dict[str, pd.DataFrame] = {}
        if rows is not None and len(rows):
            h = normalise_history(rows)
            self._cards = {card: g.reset_index(drop=True) for card, g in h.groupby("cc_num", sort=False)}

    @classmethod
    def from_parquet(cls, path: str | Path) -> "HistoryStore":
        """Build a store from a parquet file with the ``HISTORY_COLUMNS``."""
        return cls(pd.read_parquet(path, columns=[c for c in HISTORY_COLUMNS if c != "trans_num"] + ["trans_num"]))

    def __len__(self) -> int:
        return sum(len(g) for g in self._cards.values())

    @property
    def cards(self) -> list[str]:
        """Card ids in the store."""
        return list(self._cards)

    def recent(self, cc_num: str, before: pd.Timestamp, max_rows: int | None = None) -> pd.DataFrame:
        """The card's transactions strictly before ``before``, oldest first; only the latest ``max_rows`` if given."""
        g = self._cards.get(str(cc_num))
        if g is None:
            return normalise_history(None)
        out = g[g["trans_time"] < pd.Timestamp(before)]
        return out.tail(max_rows) if max_rows is not None else out

    def add(self, tx: dict) -> None:
        """Append one transaction (a dict accepted by :func:`normalise_transaction`) to its card's history."""
        t = normalise_transaction(tx)
        row = normalise_history(pd.DataFrame([{c: t[c] for c in HISTORY_COLUMNS}]))
        card = t["cc_num"]
        self._cards[card] = normalise_history(pd.concat([self._cards[card], row], ignore_index=True)) if card in self._cards else row
