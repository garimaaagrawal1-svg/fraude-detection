"""Time-window embedding lookup for the graph agent, with no dependency on torch or torch_geometric.

``src/graph/embeddings.py`` derives per-window embeddings from the trained GNN (that needs torch). This module only reads
the saved arrays and looks them up, so a saved graph agent, and the inference pipeline and the app that use it, can run
with numpy and pandas alone.

Unknown ids. A card or merchant that is not in the train graph (never seen in training, or absent from the id maps
altogether) gets a zero vector and a flag, because the GNN was never fitted on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

INFO_NAME = "embeddings_by_window_info"
SECONDS_PER_DAY = 86_400


def embedding_suffix(model: str) -> str:
    """File name suffix: none for GraphSAGE (``card_emb.npy``), ``_gat`` for the GAT variant."""
    return "" if model == "sage" else f"_{model}"


def window_file_names(model: str) -> tuple[str, str, str]:
    """Names of the card, merchant and info files for a model variant (``_gat`` suffix for GAT)."""
    s = embedding_suffix(model)
    return f"card_emb_by_window{s}.npy", f"merchant_emb_by_window{s}.npy", f"{INFO_NAME}{s}.json"


class EmbeddingLookup:
    """Looks up the window embeddings of the card and merchant of each transaction.

    Args:
        directory: folder with the window ``.npy`` files, their info file and ``id_maps.json``.
        model: ``sage`` or ``gat`` (selects the file names).
    """

    def __init__(self, directory: Path, model: str = "sage") -> None:
        card_name, merchant_name, info_name = window_file_names(model)
        info = json.loads((directory / info_name).read_text(encoding="utf-8"))
        ids = json.loads((directory / info["ids"]).read_text(encoding="utf-8"))
        self.card = np.load(directory / card_name, mmap_mode="r")
        self.merchant = np.load(directory / merchant_name, mmap_mode="r")
        self.dim = int(info["dim"])
        self.window_ids = np.asarray(info["window_ids"], dtype="int64")
        self.width = int(info["window_days"]) * SECONDS_PER_DAY
        self.t0 = pd.Timestamp(info["t0"])
        self.n_known = {"card": int(info["n_train"]["card"]), "merchant": int(info["n_train"]["merchant"])}
        self._index = {"card": pd.Index(ids["card"]), "merchant": pd.Index(ids["merchant"])}

    def window_index(self, trans_time: pd.Series) -> np.ndarray:
        """Index of the latest window starting at or before each time (never a later window).

        Times before the first window use the first window; times after the last use the last.
        """
        seconds = ((pd.to_datetime(trans_time) - self.t0) // pd.Timedelta(seconds=1)).to_numpy("int64")
        return np.clip(np.searchsorted(self.window_ids, seconds // self.width, side="right") - 1, 0, None)

    def _vectors(self, table: np.ndarray, kind: str, keys: pd.Series, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = self._index[kind].get_indexer(pd.Index(keys.astype(str)))
        unseen = (pos < 0) | (pos >= self.n_known[kind])
        vectors = np.asarray(table[w, np.where(unseen, 0, pos)], dtype="float32")
        vectors[unseen] = 0.0
        return vectors, unseen

    def lookup(self, cc_num: pd.Series, merchant: pd.Series, trans_time: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(card vectors, merchant vectors, card_unseen, merchant_unseen)`` for the given transactions.

        Unknown ids (not in the train graph) give a zero vector and an ``unseen`` flag of True.
        """
        w = self.window_index(trans_time)
        card, card_unseen = self._vectors(self.card, "card", cc_num, w)
        merch, merchant_unseen = self._vectors(self.merchant, "merchant", merchant, w)
        return card, merch, card_unseen, merchant_unseen
