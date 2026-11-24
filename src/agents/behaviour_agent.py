"""Behaviour agent: does this transaction look unlike the card's own habits?

Inputs are behavioural and location features only (no raw amount, no timing features). An Isolation
Forest fit on genuine train transactions adds an anomaly score as one more input to the XGBoost model.
The Isolation Forest sees each tree's 256-row subsample of train, so for the million-row train set a
row's own influence on its score is negligible and train/val/test scores are comparable.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.agents.xgb_agent import TARGET, XGBRiskAgent
from src.config import SEED
from src.features.behavioural import BEHAVIOURAL_FEATURES
from src.features.location import LOCATION_FEATURES

logger = logging.getLogger(__name__)

# distance_km is the row-level location feature that the location module reuses from the basic set.
BEHAVIOUR_FEATURES: tuple[str, ...] = (*BEHAVIOURAL_FEATURES, *LOCATION_FEATURES, "distance_km")
ANOMALY_COLUMN = "iforest_anomaly"


class BehaviourAgent(XGBRiskAgent):
    """XGBoost on behavioural + location features plus an Isolation Forest anomaly score."""

    def __init__(self, n_trees: int = 100) -> None:
        super().__init__("behaviour", BEHAVIOUR_FEATURES)
        self.n_trees = n_trees
        self.medians: np.ndarray | None = None
        self.iforest: IsolationForest | None = None

    def _impute(self, df: pd.DataFrame) -> np.ndarray:
        """Feature matrix with NaN replaced by the genuine-train median (Isolation Forest needs no NaN)."""
        X = df[list(self.feature_columns)].to_numpy("float64")
        return np.where(np.isnan(X), self.medians, X)

    def _fit_extras(self, train: pd.DataFrame) -> None:
        genuine = train[train[TARGET] == 0]
        self.medians = np.nanmedian(genuine[list(self.feature_columns)].to_numpy("float64"), axis=0)
        self.iforest = IsolationForest(n_estimators=self.n_trees, random_state=SEED, n_jobs=-1)
        self.iforest.fit(self._impute(genuine))
        logger.info("Isolation Forest fitted on %d genuine train rows", len(genuine))

    def anomaly_score(self, df: pd.DataFrame) -> np.ndarray:
        """Isolation Forest anomaly score per row in (0, 1); higher = more anomalous."""
        if self.iforest is None:
            raise RuntimeError("behaviour agent is not fitted")
        return -self.iforest.score_samples(self._impute(df))

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        base = df[list(self.feature_columns)].to_numpy("float64")
        return np.column_stack([base, self.anomaly_score(df)])

    @property
    def matrix_columns(self) -> tuple[str, ...]:
        return (*self.feature_columns, ANOMALY_COLUMN)
