"""Logistic-regression stacking of the agents' risks, with the validation period split by time.

Project rule (CLAUDE.md): split the validation period by time. The earlier half calibrates the agents; the
later half trains the fusion layer and chooses its threshold. Fusion is never trained on scores calibrated on
the same rows. So, from the agents' *raw* scores on validation:

1. each agent gets a new isotonic calibrator fitted on the earlier half only (the calibrators saved with the
   agents were fitted on all of validation and are not used here);
2. the meta-learner is fitted on the later half only, on the three recalibrated risks;
3. the test period is only scored.

The meta-learner is an ordinary (unweighted, L2, C = 1) logistic regression, so its output is a probability.
Inputs are the recalibrated risks (``transform="prob"``) or their logits (``"logit"``), optionally with the
pairwise products of the inputs (``interactions=True``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.config import SEED
from src.data.split import validation_cutoff

AGENTS: tuple[str, ...] = ("graph", "behaviour", "temporal")
LOGIT_EPS = 1e-4


def split_validation_by_time(times: pd.Series, fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Boolean masks of the earlier and the later part of the validation period, and the boundary time.

    The boundary is the point of the validation *time span* at ``fraction`` of the way through (default: the
    midpoint), the same way validation itself was cut from the training file. Rows before it calibrate the agents;
    rows at or after it train the fusion layer.
    """
    cutoff = validation_cutoff(times, 1.0 - fraction)
    early = (times < cutoff).to_numpy()
    return early, ~early, cutoff


def fit_calibrators(raw: dict[str, np.ndarray], y: np.ndarray) -> dict[str, IsotonicRegression]:
    """One isotonic calibrator per agent, fitted on the given rows (the earlier half of validation)."""
    out = {}
    for name, scores in raw.items():
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        out[name] = iso.fit(scores, y)
    return out


def meta_features(risks: dict[str, np.ndarray], agents: tuple[str, ...], transform: str, interactions: bool) -> tuple[np.ndarray, list[str]]:
    """Input matrix of the meta-learner and its column names."""
    cols = []
    for name in agents:
        r = np.asarray(risks[name], dtype="float64")
        if transform == "logit":
            r = np.log(np.clip(r, LOGIT_EPS, 1 - LOGIT_EPS) / (1 - np.clip(r, LOGIT_EPS, 1 - LOGIT_EPS)))
        elif transform != "prob":
            raise ValueError(f"transform must be 'prob' or 'logit', got {transform!r}")
        cols.append(r)
    names = [f"{transform}({a})" if transform == "logit" else a for a in agents]
    if interactions:
        for (i, a), (j, b) in combinations(enumerate(agents), 2):
            cols.append(cols[i] * cols[j])
            names.append(f"{a}*{b}")
    return np.column_stack(cols), names


@dataclass
class FusionModel:
    """Calibrators (earlier half of validation) plus the logistic-regression meta-learner (later half)."""

    agents: tuple[str, ...]
    calibrators: dict[str, IsotonicRegression]
    classifier: LogisticRegression
    transform: str
    interactions: bool
    calibration_end: pd.Timestamp  # last time of a row used to calibrate the agents
    fusion_start: pd.Timestamp  # first time of a row used to fit the meta-learner (always after calibration_end)

    def risks(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Recalibrated risk of each agent from its raw score."""
        return {a: np.clip(self.calibrators[a].predict(raw[a]), 0.0, 1.0) for a in self.agents}

    def score(self, raw: dict[str, np.ndarray]) -> np.ndarray:
        """Fused risk (a probability) from the agents' raw scores."""
        x, _ = meta_features(self.risks(raw), self.agents, self.transform, self.interactions)
        return self.classifier.predict_proba(x)[:, 1]

    def weights(self) -> pd.DataFrame:
        """Learned weights: one row per input, plus the intercept (weights act on the log-odds)."""
        _, names = meta_features({a: np.zeros(1) for a in self.agents}, self.agents, self.transform, self.interactions)
        return pd.DataFrame({"feature": [*names, "intercept"], "weight": [*self.classifier.coef_[0], float(self.classifier.intercept_[0])]})

    def save(self, path: str | Path) -> Path:
        """Pickle the model with joblib (compressed)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FusionModel":
        """Load a model saved with :meth:`save`."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} holds a {type(model).__name__}")
        return model


def fit_fusion(raw: dict[str, np.ndarray], y: np.ndarray, times: pd.Series, transform: str = "prob", interactions: bool = False,
               fraction: float = 0.5, agents: tuple[str, ...] = AGENTS) -> FusionModel:
    """Fit calibrators on the earlier half of validation and the meta-learner on the later half.

    Args:
        raw: each agent's raw score on every validation row.
        y: validation labels.
        times: validation transaction times.
        transform: ``prob`` (the risks) or ``logit`` as meta-learner inputs.
        interactions: add pairwise products of the inputs.
        fraction: where in the validation period the split falls (0.5 = midpoint).
    """
    y = np.asarray(y)
    early, late, _ = split_validation_by_time(pd.Series(times), fraction)
    calibrators = fit_calibrators({a: np.asarray(raw[a])[early] for a in agents}, y[early])
    fitted = FusionModel(agents, calibrators, LogisticRegression(C=1.0, max_iter=5000, random_state=SEED), transform, interactions,
                         pd.Timestamp(pd.Series(times)[early].max()), pd.Timestamp(pd.Series(times)[late].min()))
    x, _ = meta_features(fitted.risks({a: np.asarray(raw[a])[late] for a in agents}), agents, transform, interactions)
    fitted.classifier.fit(x, y[late])
    return fitted


# ---------------------------------------------------------------------------- choosing the meta-learner's form

def select_variant(raw: dict[str, np.ndarray], y: np.ndarray, times: pd.Series, variants: dict[str, tuple[str, bool]],
                   fraction: float = 0.5, n_splits: int = 5, agents: tuple[str, ...] = AGENTS) -> pd.DataFrame:
    """Choose the form of the meta-learner with validation data only (never test).

    The agents are recalibrated on the earlier half of validation. Each variant (``{name: (transform, interactions)}``)
    is then scored on the later half by stratified ``n_splits``-fold cross-validation: its out-of-fold probabilities are
    pooled and their PR-AUC is the score. The variant with the highest out-of-fold PR-AUC is selected (the first one on a tie).

    Returns:
        One row per variant: ``variant, transform, interactions, n_inputs, cv_pr_auc, in_sample_pr_auc, selected``.
    """
    y = np.asarray(y)
    early, late, _ = split_validation_by_time(pd.Series(times), fraction)
    calibrators = fit_calibrators({a: np.asarray(raw[a])[early] for a in agents}, y[early])
    risks = {a: np.clip(calibrators[a].predict(np.asarray(raw[a])[late]), 0.0, 1.0) for a in agents}
    y_late = y[late]
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y_late)), y_late))
    rows = []
    for name, (transform, interactions) in variants.items():
        x, _ = meta_features(risks, agents, transform, interactions)
        out_of_fold = np.zeros(len(y_late))
        for train, test in folds:
            out_of_fold[test] = LogisticRegression(C=1.0, max_iter=5000, random_state=SEED).fit(x[train], y_late[train]).predict_proba(x[test])[:, 1]
        full = LogisticRegression(C=1.0, max_iter=5000, random_state=SEED).fit(x, y_late)
        rows.append({"variant": name, "transform": transform, "interactions": interactions, "n_inputs": x.shape[1],
                     "cv_pr_auc": float(average_precision_score(y_late, out_of_fold)),
                     "in_sample_pr_auc": float(average_precision_score(y_late, full.predict_proba(x)[:, 1]))})
    table = pd.DataFrame(rows)
    table["selected"] = table.index == int(table["cv_pr_auc"].idxmax())
    return table


# ---------------------------------------------------------------------------- baselines

def average_risk(risks: dict[str, np.ndarray], agents: tuple[str, ...] = AGENTS) -> np.ndarray:
    """Plain mean of the agents' risks."""
    return np.mean([risks[a] for a in agents], axis=0)


def max_risk(risks: dict[str, np.ndarray], agents: tuple[str, ...] = AGENTS) -> np.ndarray:
    """Largest risk among the agents."""
    return np.max([risks[a] for a in agents], axis=0)


def best_single_agent(risks: dict[str, np.ndarray], y: np.ndarray, agents: tuple[str, ...] = AGENTS) -> str:
    """The agent with the highest PR-AUC on the given rows (use validation rows, never test rows)."""
    return max(agents, key=lambda a: average_precision_score(y, risks[a]))
