"""Handcrafted graph features for the graph agent: degrees and a merchant fraud share.

Every value is "as of the transaction": it uses only transactions strictly before its time.

- ``card_degree``: number of distinct merchants the card has paid before (neighbours of the card in the
  transaction graph). Uses all earlier transactions of any split; no labels.
- ``merchant_degree``: number of distinct cards that have paid the merchant before. No labels.
- ``merchant_fraud_share``: fraction of the merchant's earlier **training** transactions that were fraud.
  Only labels of training rows are ever read. For a training row the share covers the training rows before
  it (so a row's own label, and later labels, are never in its feature); for a validation or test row every
  training row is earlier, so it is the merchant's share over the whole training period. NaN while the
  merchant has fewer than ``MIN_LABELLED`` earlier training transactions (too little evidence).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

GRAPH_FEATURES: tuple[str, ...] = ("card_degree", "merchant_degree", "merchant_fraud_share")
MIN_LABELLED = 20
SPLITS: tuple[str, ...] = ("train", "val", "test")


def graph_features_path(split: str):
    """Path of ``data/processed/graph_features_<split>.parquet``."""
    return config.PROCESSED_DIR / f"graph_features_{split}.parquet"


def _first_seen_counts(group: np.ndarray, other: np.ndarray, t: np.ndarray, span: int) -> np.ndarray:
    """For each row: distinct ``other`` values seen with the same ``group`` value at times strictly before ``t``.

    A value counts from the time of its first occurrence with that group.
    """
    pairs = pd.DataFrame({"g": group, "o": other, "t": t}).groupby(["g", "o"], sort=False)["t"].min().reset_index()
    first_keys = np.sort(pairs["g"].to_numpy("int64") * span + pairs["t"].to_numpy("int64"))
    base = group.astype("int64") * span
    return np.searchsorted(first_keys, base + t, side="left") - np.searchsorted(first_keys, base, side="left")


def compute_graph_features(tx: pd.DataFrame, is_train: np.ndarray, fraud: np.ndarray) -> pd.DataFrame:
    """The three features for every row of ``tx``, in ``tx``'s row order.

    Args:
        tx: transactions with ``cc_num``, ``merchant`` and ``trans_time`` (any order).
        is_train: boolean mask of the training rows.
        fraud: 0/1 label per row. Only entries where ``is_train`` is true are read.

    Returns:
        A frame with columns ``GRAPH_FEATURES`` (``card_degree`` and ``merchant_degree`` as ints).
    """
    is_train = np.asarray(is_train, dtype=bool)
    t = ((tx["trans_time"] - tx["trans_time"].min()) // pd.Timedelta(seconds=1)).to_numpy("int64")
    card = pd.factorize(tx["cc_num"].astype(str))[0].astype("int64")
    merchant = pd.factorize(tx["merchant"].astype(str))[0].astype("int64")
    span = int(t.max()) + 2

    card_degree = _first_seen_counts(card, merchant, t, span)
    merchant_degree = _first_seen_counts(merchant, card, t, span)

    # fraud among the merchant's training rows strictly before each row's time
    tr = np.flatnonzero(is_train)
    keys = merchant[tr] * span + t[tr]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    cum = np.concatenate([[0], np.cumsum(np.asarray(fraud)[tr][order].astype("int64"))])
    base = merchant * span
    lo, hi = np.searchsorted(keys, base, side="left"), np.searchsorted(keys, base + t, side="left")
    n_before, fraud_before = hi - lo, cum[hi] - cum[lo]
    share = np.where(n_before >= MIN_LABELLED, fraud_before / np.maximum(n_before, 1), np.nan)

    return pd.DataFrame({"card_degree": card_degree.astype("int32"), "merchant_degree": merchant_degree.astype("int32"),
                         "merchant_fraud_share": share}, index=tx.index)


def build_graph_features() -> dict[str, pd.DataFrame]:
    """Compute the features over train, validation and test together and write one Parquet file per split.

    Reads ``sparkov_{split}.parquet`` (ids, time and the training labels). The output has ``trans_num``,
    ``merchant`` (needed to look up merchant embeddings) and the three features, in the rows' original order.
    """
    cols = ["trans_num", "cc_num", "merchant", "trans_time", "is_fraud"]
    frames = [pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=cols).assign(split=i)
              for i, s in enumerate(SPLITS)]
    tx = pd.concat(frames, ignore_index=True)
    feats = compute_graph_features(tx, (tx["split"] == 0).to_numpy(), tx["is_fraud"].to_numpy())
    out = pd.concat([tx[["trans_num", "merchant"]].astype({"merchant": str}), feats], axis=1)
    result = {}
    for i, split in enumerate(SPLITS):
        part = out[tx["split"] == i].reset_index(drop=True)
        part.to_parquet(graph_features_path(split), index=False)
        logger.info("Wrote %s (%d rows)", graph_features_path(split).name, len(part))
        result[split] = part
    return result
