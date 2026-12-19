"""Per-merchant statistics for the graph features that cannot come from one card's history.

- ``merchant_degree`` at time t: distinct cards that paid the merchant before t. Stored as, for each merchant, the sorted times
  at which each card first paid it; the degree at t is how many of those are earlier than t.
- ``merchant_fraud_share``: the merchant's fraud share over the **training** period (needs at least ``MIN_LABELLED`` labelled
  transactions), frozen. It is only valid for transactions after the training period, so before that it is returned as NaN.

The table is a snapshot built from the processed data; the pipeline does not update it.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features.graph_features import MIN_LABELLED

EPOCH = pd.Timestamp("1970-01-01")
DEFAULT_PATH = config.MODELS_DIR / "inference" / "merchant_stats.joblib"


def epoch_seconds(times) -> np.ndarray:
    """Whole seconds since 1970 of timestamps, whatever their datetime unit."""
    return ((pd.to_datetime(pd.Series(times)) - EPOCH) // pd.Timedelta(seconds=1)).to_numpy("int64")


class MerchantStats:
    """Merchant degree over time and the frozen training-period fraud share."""

    def __init__(self, merchants: list[str], offsets: np.ndarray, first_times: np.ndarray, fraud_share: np.ndarray, train_end: int) -> None:
        self.merchants = list(merchants)
        self.offsets = np.asarray(offsets, dtype="int64")
        self.first_times = np.asarray(first_times, dtype="int64")
        self._fraud_share = np.asarray(fraud_share, dtype="float64")
        self.train_end = int(train_end)
        self._index = {m: i for i, m in enumerate(self.merchants)}

    @classmethod
    def from_transactions(cls, tx: pd.DataFrame, is_train: np.ndarray) -> "MerchantStats":
        """Build from transactions with ``cc_num, merchant, trans_time, is_fraud`` and a mask of the training rows.

        Only the labels of training rows are read.
        """
        is_train = np.asarray(is_train, dtype=bool)
        seconds = epoch_seconds(tx["trans_time"])
        frame = pd.DataFrame({"merchant": tx["merchant"].astype(str).to_numpy(), "cc_num": tx["cc_num"].astype(str).to_numpy(), "t": seconds})
        first = frame.groupby(["merchant", "cc_num"], sort=True)["t"].min().reset_index().sort_values(["merchant", "t"], kind="stable")
        merchants = sorted(first["merchant"].unique())
        counts = first.groupby("merchant", sort=True).size().reindex(merchants).to_numpy()
        offsets = np.r_[0, np.cumsum(counts)]
        labelled = pd.DataFrame({"merchant": frame["merchant"][is_train].to_numpy(), "fraud": np.asarray(tx["is_fraud"])[is_train]})
        by = labelled.groupby("merchant")["fraud"].agg(["size", "sum"]).reindex(merchants)
        share = np.where(by["size"].fillna(0) >= MIN_LABELLED, by["sum"] / by["size"], np.nan)
        return cls(merchants, offsets, first["t"].to_numpy(), share, int(seconds[is_train].max()))

    def degree(self, merchant: str, when) -> int:
        """Distinct cards that paid ``merchant`` strictly before ``when`` (0 for an unknown merchant)."""
        i = self._index.get(str(merchant))
        if i is None:
            return 0
        times = self.first_times[self.offsets[i]:self.offsets[i + 1]]
        return int(np.searchsorted(times, int(epoch_seconds([when])[0]), side="left"))

    def fraud_share(self, merchant: str, when) -> float:
        """Frozen training-period fraud share; NaN for an unknown merchant, too little evidence, or a time inside the training period."""
        i = self._index.get(str(merchant))
        if i is None or int(epoch_seconds([when])[0]) <= self.train_end:
            return float("nan")
        return float(self._fraud_share[i])

    def save(self, path: str | Path = DEFAULT_PATH) -> Path:
        """Write the table with joblib (compressed)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"merchants": self.merchants, "offsets": self.offsets, "first_times": self.first_times, "fraud_share": self._fraud_share,
                     "train_end": self.train_end}, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "MerchantStats":
        """Read a table written by :meth:`save`."""
        d = joblib.load(path)
        return cls(d["merchants"], d["offsets"], d["first_times"], d["fraud_share"], d["train_end"])


def build_merchant_stats(path: str | Path = DEFAULT_PATH) -> Path:
    """Build the table from the processed Sparkov splits (train, validation and test) and save it."""
    cols = ["cc_num", "merchant", "trans_time", "is_fraud"]
    frames = [pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=cols).assign(split=i) for i, s in enumerate(("train", "val", "test"))]
    tx = pd.concat(frames, ignore_index=True)
    return MerchantStats.from_transactions(tx, (tx["split"] == 0).to_numpy()).save(path)
