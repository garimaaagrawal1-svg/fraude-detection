"""Node id mappings and location grid cells for the transaction graph.

Node ids are positions in a per-type list of keys. Keys of entities that appear in the training
period come first (sorted, so the order never depends on row order), followed by entities that
first appear later (also sorted). The train graph therefore uses the first ``n_train`` ids of every
type, and the same id means the same entity in the train graph and in the full graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NODE_TYPES: tuple[str, ...] = ("card", "merchant", "location", "category")
GRID_DEGREES = 1.0  # location cells are 1 x 1 degree (about 111 km north-south)


def cell_indices(lat, lon, grid: float = GRID_DEGREES) -> tuple[np.ndarray, np.ndarray]:
    """Integer (row, col) grid cell of each point, using floor division so negative longitudes work.

    A point at latitude 36.99 and longitude -81.17 falls in row 36, column -82 for a 1 degree grid.
    """
    rows = np.floor(np.asarray(lat, dtype="float64") / grid).astype("int64")
    cols = np.floor(np.asarray(lon, dtype="float64") / grid).astype("int64")
    return rows, cols


def cell_key(row: int, col: int) -> str:
    """Text key of a grid cell, for example ``"36_-82"``."""
    return f"{int(row)}_{int(col)}"


def cell_keys(rows, cols) -> list[str]:
    """Keys for arrays of cell rows and columns."""
    return [cell_key(r, c) for r, c in zip(np.asarray(rows).tolist(), np.asarray(cols).tolist())]


def cell_center(key: str, grid: float = GRID_DEGREES) -> tuple[float, float]:
    """(latitude, longitude) of the centre of the cell with this key."""
    row, col = (int(part) for part in key.split("_"))
    return (row + 0.5) * grid, (col + 0.5) * grid


def ordered_ids(train_keys, all_keys) -> tuple[list[str], int]:
    """Keys seen in training (sorted), then the other keys (sorted); and the count of the first group."""
    train_set = set(train_keys)
    first = sorted(train_set)
    rest = sorted(set(all_keys) - train_set)
    return first + rest, len(first)


@dataclass(frozen=True)
class NodeMappings:
    """Keys of every node type in id order, and how many of them belong to the train graph."""

    ids: dict[str, list[str]]
    n_train: dict[str, int]
    grid_degrees: float = GRID_DEGREES

    def size(self, node_type: str, train_only: bool = False) -> int:
        """Number of nodes of ``node_type`` in the train graph or in the full graph."""
        return self.n_train[node_type] if train_only else len(self.ids[node_type])

    def lookup(self, node_type: str, keys) -> np.ndarray:
        """Node ids (int64) for ``keys``; raises KeyError naming a few keys that have no node."""
        index = pd.Index(self.ids[node_type])
        found = index.get_indexer(pd.Index(keys))
        if (found < 0).any():
            missing = pd.Index(keys)[found < 0].unique()[:3].tolist()
            raise KeyError(f"{node_type} keys without a node, for example {missing}")
        return found.astype("int64")

    def to_dict(self) -> dict:
        """JSON-ready dictionary."""
        return {"grid_degrees": self.grid_degrees,
                "node_types": {t: {"n_train": self.n_train[t], "n_full": len(self.ids[t]), "ids": self.ids[t]}
                               for t in NODE_TYPES}}

    @classmethod
    def from_dict(cls, doc: dict) -> "NodeMappings":
        """Rebuild from :meth:`to_dict` output."""
        nodes = doc["node_types"]
        return cls(ids={t: list(nodes[t]["ids"]) for t in NODE_TYPES},
                   n_train={t: int(nodes[t]["n_train"]) for t in NODE_TYPES},
                   grid_degrees=float(doc["grid_degrees"]))
