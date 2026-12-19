"""SentinelPipeline: score one transaction with the saved agents, the fusion layer and the risk bands.

Load once, then call :meth:`SentinelPipeline.score` per transaction::

    pipeline = SentinelPipeline.load(history_store=HistoryStore.from_parquet(path))
    result = pipeline.score({"cc_num": "...", "trans_time": "2020-08-01 23:10:00", "merchant": "...", "category": "shopping_net",
                             "amt": 912.5, "merch_lat": 40.1, "merch_long": -80.2, "city_pop": 4500,
                             "age": 41.3, "is_male": 0, "distance_km": 77.0})

How a transaction is scored
---------------------------
1. The card's earlier transactions (given as ``history``, or taken from the pipeline's history store) are put in front of the new
   transaction and the **same feature code as the offline pipeline** (``src.features.build.compute_features``) is run on that
   frame, so the card-history features are identical to the offline ones whenever the history is complete.
2. The graph features come from the card's history (``card_degree``) and from a precomputed merchant table (``merchant_degree``
   and the frozen training-period ``merchant_fraud_share``).
3. The graph agent looks up the card and merchant GNN embeddings of the transaction's time window (saved arrays; unknown ids get a
   zero vector and a flag). The three agents score, the fusion layer combines their recalibrated risks, and the probability is
   mapped to a band with the thresholds in ``models/fusion/bands.json``.

If the history is cut to the most recent rows (``max_history_rows``), the running statistics (mean, median, shares, counts) are
computed over that window only and the scores differ from the offline ones; ``src/run_inference.py`` measures by how much.

Nothing here imports torch or torch_geometric.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.agents.behaviour_agent import BehaviourAgent
from src.agents.graph_agent import FLAG_COLUMNS, GraphAgent, stored_dir
from src.agents.temporal_agent import TemporalAgent
from src.features.basic import SPARKOV_CATEGORIES
from src.features.build import ALL_FEATURES, ENGINEERED_FEATURES, compute_features
from src.features.graph_features import GRAPH_FEATURES
from src.fusion.risk_bands import assign_bands, load_bands
from src.fusion.stacking import AGENTS, FusionModel
from src.inference.history import HISTORY_COLUMNS, HistoryStore, normalise_history, normalise_transaction
from src.inference.merchant_stats import MerchantStats

logger = logging.getLogger(__name__)

AGENT_CLASSES = {"graph": GraphAgent, "behaviour": BehaviourAgent, "temporal": TemporalAgent}
MODEL_INPUTS: tuple[str, ...] = (*ALL_FEATURES, *GRAPH_FEATURES)


class SentinelPipeline:
    """Saved agents + fusion + bands + merchant table, ready to score single transactions.

    Args:
        agents: the three fitted agents by name.
        fusion: the fitted fusion model.
        thresholds: band thresholds (``medium``, ``high``, ``critical``).
        merchant_stats: merchant degree and fraud-share table.
        history_store: where to find a card's earlier transactions when ``score`` is not given a history.
        max_history_rows: use at most this many of the card's most recent earlier transactions (None = all that are available).
    """

    def __init__(self, agents: dict, fusion: FusionModel, thresholds: dict[str, float], merchant_stats: MerchantStats,
                 history_store: HistoryStore | None = None, max_history_rows: int | None = None) -> None:
        self.agents, self.fusion, self.thresholds, self.merchant_stats = agents, fusion, thresholds, merchant_stats
        self.history_store, self.max_history_rows = history_store, max_history_rows
        self._prepare_for_single_rows()

    @classmethod
    def load(cls, models_dir: str | Path | None = None, history_store: HistoryStore | None = None,
             max_history_rows: int | None = None) -> "SentinelPipeline":
        """Load everything from ``models/`` once (agents, fusion model, bands, merchant table, embeddings)."""
        base = Path(models_dir) if models_dir else config.MODELS_DIR
        agents = {name: AGENT_CLASSES[name].load(base / "agents" / f"{name}.joblib") for name in AGENTS}
        agents["graph"].embedding_dir = stored_dir(base / "embeddings")
        agents["graph"]._lookup = None
        _ = agents["graph"].lookup  # open the embedding files now rather than on the first transaction
        return cls(agents, FusionModel.load(base / "fusion" / "fusion_lr.joblib"), load_bands(base / "fusion" / "bands.json"),
                   MerchantStats.load(base / "inference" / "merchant_stats.joblib"), history_store, max_history_rows)

    def _prepare_for_single_rows(self) -> None:
        """One row at a time: threads only add overhead, so tell XGBoost and the Isolation Forest to use one."""
        for agent in self.agents.values():
            agent.model.set_params(n_jobs=1)
        self.agents["behaviour"].iforest.set_params(n_jobs=1)

    # ------------------------------------------------------------------ features

    def _history(self, tx: dict, history: pd.DataFrame | None) -> pd.DataFrame:
        """The card's strictly earlier transactions, oldest first, at most ``max_history_rows`` of them."""
        t, card = tx["trans_time"], tx["cc_num"]
        if history is None:
            return self.history_store.recent(card, t, self.max_history_rows) if self.history_store is not None else normalise_history(None)
        h = normalise_history(history)
        h = h[(h["cc_num"] == card) & (h["trans_time"] < t)]
        return h.tail(self.max_history_rows) if self.max_history_rows is not None else h

    def build_features(self, tx: dict, history: pd.DataFrame | None = None) -> pd.DataFrame:
        """One-row frame with every model input (basic, engineered and graph features) and the ids the embedding lookup needs."""
        t = normalise_transaction(tx)
        hist = self._history(t, history)
        new = pd.DataFrame([{c: t[c] for c in HISTORY_COLUMNS}])
        frame = pd.concat([hist[list(HISTORY_COLUMNS)], new], ignore_index=True)
        engineered = compute_features(frame).iloc[-1]
        when = t["trans_time"]
        values = {"amt": t["amt"], "hour": when.hour, "day_of_week": when.day_of_week, "age": t["age"], "is_male": t["is_male"],
                  "distance_km": t["distance_km"], "city_pop": t["city_pop"]}
        values.update({f"cat_{c}": float(t["category"] == c) for c in SPARKOV_CATEGORIES})
        values.update({name: engineered[name] for name in ENGINEERED_FEATURES})
        values["card_degree"] = int(hist["merchant"].nunique())
        values["merchant_degree"] = self.merchant_stats.degree(t["merchant"], when)
        values["merchant_fraud_share"] = self.merchant_stats.fraud_share(t["merchant"], when)
        row = pd.DataFrame([{**{name: float(values[name]) for name in MODEL_INPUTS}, "cc_num": t["cc_num"], "merchant": t["merchant"],
                             "trans_time": when}])
        row.attrs["history_rows"] = len(hist)
        return row

    # ------------------------------------------------------------------ scoring

    def score(self, tx: dict, history: pd.DataFrame | None = None) -> dict:
        """Score one transaction.

        Args:
            tx: the transaction (see ``normalise_transaction`` for the fields).
            history: the card's earlier transactions (columns of ``HISTORY_COLUMNS``; other cards and later rows are ignored). If None,
                the pipeline's history store is used; with no store the card is treated as new.

        Returns:
            ``probability`` (fused fraud probability), ``band`` (Low, Medium, High or Critical), ``agent_scores`` (the three recalibrated
            agent risks that the fusion layer combines) and ``features_used`` (every model input by name; NaN shown as None; the two
            ``unseen`` flags say whether the card or merchant had no embedding).
        """
        row = self.build_features(tx, history)
        raw = {name: agent.raw_score(row) for name, agent in self.agents.items()}
        probability = float(self.fusion.score(raw)[0])
        risks = self.fusion.risks(raw)
        card_vec, _, card_unseen, merchant_unseen = self.agents["graph"].lookup.lookup(row["cc_num"], row["merchant"], row["trans_time"])
        features = {name: (None if np.isnan(row[name].iloc[0]) else float(row[name].iloc[0])) for name in MODEL_INPUTS}
        features[FLAG_COLUMNS[0]], features[FLAG_COLUMNS[1]] = float(card_unseen[0]), float(merchant_unseen[0])
        return {"probability": probability, "band": str(assign_bands(np.array([probability]), self.thresholds)[0]),
                "agent_scores": {name: float(risks[name][0]) for name in AGENTS}, "features_used": features}
