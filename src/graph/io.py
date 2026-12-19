"""Saving and loading the graphs and their id mappings."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch_geometric.data import HeteroData

from src import config

GRAPH_TRAIN_PATH = config.PROCESSED_DIR / "graph_train.pt"
GRAPH_FULL_PATH = config.PROCESSED_DIR / "graph_full.pt"
MAPPINGS_PATH = config.MODELS_DIR / "graph" / "mappings.json"


def save_graph(data: HeteroData, path: Path) -> Path:
    """Write a graph with ``torch.save`` and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return path


def load_graph(path: Path) -> HeteroData:
    """Load a graph written by :func:`save_graph`.

    Uses ``weights_only=False`` because a ``HeteroData`` is a pickled Python object: only load files
    this project wrote.
    """
    return torch.load(path, weights_only=False)


def save_mappings(document: dict, path: Path = MAPPINGS_PATH) -> Path:
    """Write the id mappings document as JSON (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8", newline="\n")
    return path


def load_mappings(path: Path = MAPPINGS_PATH) -> dict:
    """Read the id mappings document."""
    return json.loads(path.read_text(encoding="utf-8"))
