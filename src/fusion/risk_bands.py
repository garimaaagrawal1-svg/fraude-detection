"""Map a fused fraud probability to a risk band: Low, Medium, High or Critical.

How the thresholds are chosen (on validation rows only, never test)
------------------------------------------------------------------
Each band boundary is defined by a **precision target**. For a target, the threshold is the lowest score ``t`` such
that, among validation transactions with ``score >= t``, the share that is fraud is still at least the target. In
words: the boundary reaches as far down the ranking as it can while the alerts above it stay that reliable.

=========  =======================  ==================================================
Band       Boundary (default)       Meaning
=========  =======================  ==================================================
Critical   precision >= 0.90        nearly every alert is fraud: act automatically
High       precision >= 0.50        at least every second alert is fraud: review now
Medium     precision >= 0.10        about one alert in ten is fraud: watch / step-up
Low        below the Medium bound   not flagged
=========  =======================  ==================================================

The targets are choices (``DEFAULT_TARGETS``), not results; the thresholds follow from them and the validation
scores. A boundary is evaluated only between distinct scores, so tied scores are never split. If a target cannot be
reached at any threshold, that band is empty (threshold = infinity). Because the fraud rate of the test period can
differ from validation, the precision actually seen on test is reported next to the targets, not assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
DEFAULT_TARGETS: dict[str, float] = {"medium": 0.10, "high": 0.50, "critical": 0.90}


def precision_threshold(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Lowest threshold ``t`` with precision(``score >= t``) at least ``target``; ``inf`` if there is none."""
    if not 0.0 < target <= 1.0:
        raise ValueError(f"target must be in (0, 1], got {target}")
    scores = np.asarray(scores, dtype="float64")
    order = np.argsort(-scores, kind="stable")
    s, hits = scores[order], np.cumsum(np.asarray(y)[order])
    precision = hits / np.arange(1, len(s) + 1)
    group_end = np.r_[s[1:] != s[:-1], True]  # last row of each run of tied scores
    ok = np.flatnonzero(group_end & (precision >= target) & (hits > 0))
    return float(s[ok[-1]]) if len(ok) else float("inf")


def choose_thresholds(y: np.ndarray, scores: np.ndarray, targets: dict[str, float] | None = None) -> dict[str, float]:
    """Thresholds of the Medium, High and Critical bands from validation labels and scores."""
    targets = DEFAULT_TARGETS if targets is None else targets
    return {band: precision_threshold(y, scores, targets[band]) for band in ("medium", "high", "critical")}


def assign_bands(scores: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Band name for each score. A score equal to a threshold belongs to the higher band."""
    s = np.asarray(scores, dtype="float64")
    return np.select([s >= thresholds["critical"], s >= thresholds["high"], s >= thresholds["medium"]],
                     ["Critical", "High", "Medium"], default="Low")


def band_table(y: np.ndarray, scores: np.ndarray, thresholds: dict[str, float]) -> pd.DataFrame:
    """Per band: rows, fraud, fraud rate and share of all fraud."""
    y = np.asarray(y)
    bands = assign_bands(scores, thresholds)
    rows = []
    for band in BANDS[::-1]:
        m = bands == band
        rows.append({"band": band, "rows": int(m.sum()), "fraud": int(y[m].sum()), "fraud_rate": float(y[m].mean()) if m.any() else float("nan"),
                     "share_of_fraud": float(y[m].sum() / max(y.sum(), 1))})
    return pd.DataFrame(rows)


def save_bands(path: str | Path, thresholds: dict[str, float], targets: dict[str, float], meta: dict) -> Path:
    """Write ``bands.json`` (an infinite threshold is stored as null)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"thresholds": {k: (None if np.isinf(v) else float(v)) for k, v in thresholds.items()},
           "precision_targets": targets, "bands": list(BANDS),
           "rule": "threshold = lowest score t such that, among validation rows with score >= t, the fraud share is at least the target; "
                   "a score equal to a threshold belongs to the higher band; null = target not reachable (empty band)",
           **meta}
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    return path


def load_bands(path: str | Path) -> dict[str, float]:
    """Read thresholds written by :func:`save_bands` (null becomes infinity)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (float("inf") if v is None else float(v)) for k, v in doc["thresholds"].items()}
