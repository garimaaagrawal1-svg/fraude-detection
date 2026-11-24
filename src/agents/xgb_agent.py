"""Shared implementation: gradient-boosted classifier on a feature group + isotonic calibration."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from src.agents.base import Agent
from src.config import SEED

logger = logging.getLogger(__name__)

TARGET = "is_fraud"


class XGBRiskAgent(Agent):
    """XGBoost (class-weighted) on ``feature_columns``, calibrated with isotonic regression on validation.

    Class weighting inflates raw probabilities; the isotonic step maps them back to probabilities
    that match the validation fraud rate. Subclasses may extend the feature matrix through
    :meth:`_fit_extras` and :meth:`_matrix`.
    """

    def __init__(self, name: str, feature_columns: Sequence[str]) -> None:
        self.name = name
        self.feature_columns = tuple(feature_columns)
        self.model: XGBClassifier | None = None
        self.calibrator: IsotonicRegression | None = None
        self.fit_seconds: float = float("nan")

    # --- hooks ------------------------------------------------------------------------
    def _fit_extras(self, train: pd.DataFrame) -> None:
        """Fit anything the feature matrix needs besides XGBoost (default: nothing)."""

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Model input for ``df``: the agent's feature columns, NaN kept (XGBoost handles it)."""
        return df[list(self.feature_columns)].to_numpy("float64")

    @property
    def matrix_columns(self) -> tuple[str, ...]:
        """Names of the columns of :meth:`_matrix`, in order."""
        return self.feature_columns

    # --- interface --------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "XGBRiskAgent":
        start = time.perf_counter()
        self._fit_extras(train)
        y = train[TARGET].to_numpy("int8")
        pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
        self.model = XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED, eval_metric="aucpr",
                                   scale_pos_weight=pos_weight)
        self.model.fit(self._matrix(train), y)
        raw_val = self.raw_score(val)
        self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.calibrator.fit(raw_val, val[TARGET].to_numpy("int8"))
        self.fit_seconds = time.perf_counter() - start
        logger.info("%s fitted on %d rows with %d inputs in %.1fs", self.name, len(train),
                    len(self.matrix_columns), self.fit_seconds)
        return self

    def raw_score(self, df: pd.DataFrame) -> np.ndarray:
        """Uncalibrated XGBoost fraud probability per row."""
        if self.model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        # float64: XGBoost returns float32, and rounding would break the isotonic step's monotonicity
        return self.model.predict_proba(self._matrix(df))[:, 1].astype("float64")

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        """Map raw scores through the validation-fitted isotonic regression; result is in [0, 1]."""
        if self.calibrator is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrate(self.raw_score(df))
