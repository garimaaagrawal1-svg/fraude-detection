"""Common interface for Sentinel agents.

An agent looks at one aspect of a transaction (behaviour, timing, ...) and returns a risk score in
[0, 1]. Later layers (fusion, drift handling, explanations) rely only on this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class Agent(ABC):
    """A specialist that scores transactions.

    Attributes:
        name: short identifier, used for file names and score column prefixes.
    """

    name: str = "agent"

    @abstractmethod
    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "Agent":
        """Fit on ``train`` (must contain ``is_fraud``); use ``val`` only for calibration. Returns self."""

    @abstractmethod
    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Risk score per row of ``df`` as a float array in [0, 1] (higher = riskier)."""

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted agent to ``path`` (joblib, compressed) and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Agent":
        """Load an agent saved with :meth:`save`; raises TypeError if it is not an instance of ``cls``."""
        agent = joblib.load(path)
        if not isinstance(agent, cls):
            raise TypeError(f"{path} holds a {type(agent).__name__}, expected {cls.__name__}")
        return agent
