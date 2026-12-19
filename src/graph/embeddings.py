"""Time-respecting node embeddings per transaction, for the graph agent.

``run_gnn`` exports one final-snapshot embedding per node, which includes every edge up to the end of the data
and so cannot be used to describe a transaction at its own time. Here the trained GNN is applied once per time
window: ``card_emb_by_window.npy`` and ``merchant_emb_by_window.npy`` hold, for each window, the embeddings of
all nodes computed from the edges strictly before the window starts (the same snapshots the GNN was scored on).
A transaction uses the embeddings of the latest window starting at or before its time.

Unknown ids. A card or merchant that is not in the train graph (never seen in training, or absent from the id
maps altogether) gets a zero vector and a flag, because the GNN was never fitted on it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.graph.io import GRAPH_FULL_PATH, load_graph
from src.graph.temporal import PreparedGraph, Standardizer, SECONDS_PER_DAY
from src.graph.lookup import INFO_NAME, EmbeddingLookup, embedding_suffix, window_file_names  # noqa: F401  (re-exported)
from src.graph.train_gnn import load_checkpoint

logger = logging.getLogger(__name__)



def file_sha256(path: Path) -> str:
    """SHA-256 of a file (used to tell whether the window embeddings belong to a checkpoint)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_current(out_dir: Path, checkpoint: Path, model: str = "sage") -> bool:
    """True if the window embeddings in ``out_dir`` were made from this checkpoint."""
    card, merchant, info = (out_dir / n for n in window_file_names(model))
    if not (card.exists() and merchant.exists() and info.exists()):
        return False
    return json.loads(info.read_text(encoding="utf-8")).get("checkpoint_sha256") == file_sha256(checkpoint)


@torch.no_grad()
def export_window_embeddings(checkpoint: Path, doc: dict, out_dir: Path, graph_path: Path = GRAPH_FULL_PATH) -> list[Path]:
    """Compute embeddings of every card and merchant at the start of every time window and save them.

    Args:
        checkpoint: ``models/gnn/gnn_<model>.pt`` written by ``run_gnn``.
        doc: the id-mapping document (``models/graph/mappings.json``).
        out_dir: folder for the ``.npy`` arrays and the info file.
        graph_path: the full graph.

    Returns:
        The three written paths.
    """
    model, ckpt = load_checkpoint(checkpoint)
    cfg = ckpt["config"]
    std = Standardizer.from_dict(ckpt["standardizer"])
    graph = load_graph(graph_path)
    pg = PreparedGraph(graph, np.zeros(graph["card", "pays", "merchant"].num_edges), std, torch.device("cpu"))
    width = cfg["window_days"] * SECONDS_PER_DAY
    window_ids = np.unique(pg.time // width)
    model.eval()
    cards, merchants = [], []
    for g in window_ids:
        emb = model.encode(pg.x, pg.snapshot(int(g) * width), pg.num_nodes)
        cards.append(emb["card"].numpy().astype("float32"))
        merchants.append(emb["merchant"].numpy().astype("float32"))
    out_dir.mkdir(parents=True, exist_ok=True)
    card_name, merchant_name, info_name = window_file_names(cfg["model"])
    np.save(out_dir / card_name, np.stack(cards))
    np.save(out_dir / merchant_name, np.stack(merchants))
    info = {"window_days": cfg["window_days"], "window_ids": window_ids.tolist(), "t0": doc["time"]["t0"], "dim": cfg["hidden"],
            "n_train": {t: doc["node_types"][t]["n_train"] for t in ("card", "merchant")},
            "ids": "id_maps.json", "model": cfg["model"], "node_features": cfg["node_features"],
            "checkpoint_sha256": file_sha256(checkpoint),
            "meaning": "[window, node, dim]: embeddings from the edges strictly before the window start"}
    (out_dir / info_name).write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    logger.info("Wrote embeddings for %d windows to %s", len(window_ids), out_dir)
    return [out_dir / card_name, out_dir / merchant_name, out_dir / info_name]
