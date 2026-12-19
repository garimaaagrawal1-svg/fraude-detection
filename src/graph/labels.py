"""Fraud labels of the ``card -[pays]-> merchant`` edges.

The graphs contain no labels. Edge ``i`` of ``pays`` is transaction ``i`` of train, validation and test
in time order, so the labels are the ``is_fraud`` column of ``data/processed/features_*.parquet`` read in
that order. The order is verified against the checksum stored in ``models/graph/mappings.json``; labels
are saved as a small file so the GNN can be trained (for example in Colab) without the feature files.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.graph.build_graph import SPLITS, order_checksum

logger = logging.getLogger(__name__)

LABELS_PATH = config.PROCESSED_DIR / "graph_edge_labels.npz"


def expected_checksum(doc: dict) -> str:
    """SHA-256 of the transaction ids of the full graph's ``pays`` edges, from the mappings document."""
    return doc["pays_edge_order"]["trans_num_sha256"]["full"]


def labels_from_features(doc: dict) -> np.ndarray:
    """Labels in ``pays`` edge order, read from ``features_*.parquet`` and checked against the checksum.

    Raises:
        ValueError: if the transaction order differs from the one the graphs were built with.
    """
    frames = [pd.read_parquet(config.PROCESSED_DIR / f"features_{s}.parquet", columns=["trans_num", "is_fraud"])
              for s in SPLITS]
    tx = pd.concat(frames, ignore_index=True)
    if order_checksum(tx["trans_num"]) != expected_checksum(doc):
        raise ValueError("features_*.parquet are not in the order the graphs were built from; rerun run_features and run_graph")
    return tx["is_fraud"].to_numpy("int8")


def save_edge_labels(labels: np.ndarray, doc: dict, path: Path = LABELS_PATH) -> Path:
    """Write labels with the order checksum (compressed ``.npz``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, is_fraud=np.asarray(labels, dtype="int8"), trans_num_sha256=expected_checksum(doc))
    return path


def load_edge_labels(doc: dict, path: Path = LABELS_PATH) -> np.ndarray:
    """Read saved labels; raises ValueError if they belong to a different graph build."""
    with np.load(path) as z:
        labels, sha = z["is_fraud"], str(z["trans_num_sha256"])
    if sha != expected_checksum(doc):
        raise ValueError(f"{path} was written for a different graph build (checksum mismatch)")
    return labels


def get_edge_labels(doc: dict, path: Path = LABELS_PATH) -> np.ndarray:
    """Saved labels if present, otherwise built from the feature files (and saved)."""
    if path.exists():
        return load_edge_labels(doc, path)
    logger.info("Building edge labels from features_*.parquet")
    labels = labels_from_features(doc)
    save_edge_labels(labels, doc, path)
    return labels
