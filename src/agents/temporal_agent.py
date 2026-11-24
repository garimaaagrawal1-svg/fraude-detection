"""Temporal agent: is the timing and recent activity of this card unusual?

Inputs are the six temporal features only: transactions in the last 1h and 24h, amount spent in the
last 24h, seconds since the previous transaction, night flag and burst score.
"""

from __future__ import annotations

from src.agents.xgb_agent import XGBRiskAgent
from src.features.temporal import TEMPORAL_FEATURES

# TODO (optional, not built yet): a small sequence model (e.g. GRU) over the card's last 10
# transactions as a second temporal scorer, averaged or stacked with the XGBoost score.


class TemporalAgent(XGBRiskAgent):
    """XGBoost on temporal features, isotonic-calibrated on validation."""

    def __init__(self) -> None:
        super().__init__("temporal", TEMPORAL_FEATURES)
