"""Graph agent: tabular features plus graph features plus GNN embeddings, scored by XGBoost.

Inputs per transaction, in this order:

1. the tabular features (the same 38 basic and engineered features as the P1 XGBoost comparison);
2. the handcrafted graph features ``card_degree``, ``merchant_degree``, ``merchant_fraud_share``
   (``src/features/graph_features.py``; each is "as of the transaction" and uses training labels only);
3. the card and merchant GNN embeddings of the transaction's time window (``src/graph/embeddings.py``),
   followed by two flags ``card_unseen`` and ``merchant_unseen``. An id the GNN never saw in training gets a
   zero vector and its flag set.

The same class, with the two switches turned off, gives the controlled comparison models: tabular only, and
tabular plus graph features. The class-weighted XGBoost and the isotonic calibration on validation come from
``XGBRiskAgent``.

The embeddings are not stored in the saved agent: it keeps the folder name and loads the arrays when needed.
The GNN was trained on the training labels, so for training rows the embedding features are not out-of-sample;
validation and test rows only ever use information from before their own time.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.agents.xgb_agent import XGBRiskAgent
from src.features.graph_features import GRAPH_FEATURES
from src.graph.lookup import EmbeddingLookup

DEFAULT_EMBEDDING_DIR = config.MODELS_DIR / "embeddings"


def stored_dir(path: Path | str) -> str:
    """Folder name as saved in the agent: relative to the project root when inside it, so a saved agent still
    loads after the project is moved or cloned elsewhere."""
    p = Path(path)
    try:
        return p.resolve().relative_to(config.ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return str(p)
FLAG_COLUMNS: tuple[str, ...] = ("card_unseen", "merchant_unseen")


class GraphAgent(XGBRiskAgent):
    """XGBoost on tabular features, optionally with handcrafted graph features and GNN embeddings.

    Args:
        tabular_columns: the tabular feature columns.
        name: agent name (``graph`` for the full graph agent).
        use_graph_features: add ``GRAPH_FEATURES``.
        use_embeddings: add the window embeddings of the card and merchant and the two ``unseen`` flags. The frame given to
            ``fit`` and ``score`` must then also hold ``cc_num``, ``merchant`` and ``trans_time``.
        embedding_dir: folder with the window embeddings (default ``models/embeddings``).
        model: the GNN variant whose embeddings to use (``sage`` or ``gat``).
    """

    def __init__(self, tabular_columns: Sequence[str], name: str = "graph", use_graph_features: bool = True,
                 use_embeddings: bool = True, embedding_dir: Path | str = DEFAULT_EMBEDDING_DIR, model: str = "sage") -> None:
        columns = [*tabular_columns, *(GRAPH_FEATURES if use_graph_features else ())]
        super().__init__(name, columns)
        self.n_tabular = len(tabular_columns)
        self.use_graph_features = use_graph_features
        self.use_embeddings = use_embeddings
        self.embedding_dir = stored_dir(embedding_dir)
        self.gnn_model = model
        self._lookup: EmbeddingLookup | None = None

    # the arrays are large and live in files: keep only the folder name in a saved agent
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_lookup"] = None
        return state

    @property
    def lookup(self) -> EmbeddingLookup:
        """The embedding lookup, loaded on first use."""
        if self._lookup is None:
            folder = Path(self.embedding_dir)
            self._lookup = EmbeddingLookup(folder if folder.is_absolute() else config.ROOT_DIR / folder, self.gnn_model)
        return self._lookup

    @property
    def matrix_columns(self) -> tuple[str, ...]:
        if not self.use_embeddings:
            return self.feature_columns
        dim = self.lookup.dim
        return (*self.feature_columns, *(f"card_emb_{i}" for i in range(dim)),
                *(f"merchant_emb_{i}" for i in range(dim)), *FLAG_COLUMNS)

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        base = df[list(self.feature_columns)].to_numpy("float32")
        if not self.use_embeddings:
            return base
        card, merchant, card_unseen, merchant_unseen = self.lookup.lookup(df["cc_num"], df["merchant"], df["trans_time"])
        return np.hstack([base, card, merchant, card_unseen[:, None].astype("float32"), merchant_unseen[:, None].astype("float32")])

    def feature_groups(self) -> dict[str, str]:
        """Group of every input column: ``tabular``, ``graph_features``, ``embedding`` or ``unseen_flag``."""
        groups = {c: "tabular" for c in self.feature_columns[: self.n_tabular]}
        groups.update({c: "graph_features" for c in self.feature_columns[self.n_tabular:]})
        if self.use_embeddings:
            groups.update({c: ("unseen_flag" if c in FLAG_COLUMNS else "embedding") for c in self.matrix_columns[len(self.feature_columns):]})
        return groups
