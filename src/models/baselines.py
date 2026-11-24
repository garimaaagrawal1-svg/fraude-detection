"""Baseline classifiers and imbalance strategies, built as imblearn Pipelines.

Every pipeline is ``StandardScaler -> [sampler] -> classifier``. The scaler and any resampling
are fit inside the pipeline on the training rows only; imblearn samplers act during ``fit`` and
are skipped at predict time, so validation and test are never resampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import SEED

MODELS: tuple[str, ...] = ("logreg", "knn", "svm", "decision_tree", "random_forest", "xgboost")
STRATEGIES: tuple[str, ...] = ("none", "smote", "undersample", "class_weight")
ENSEMBLE = "soft_voting"
# Models trained on a stratified subsample because fit/predict cost grows too fast with rows.
SUBSAMPLED_MODELS: frozenset[str] = frozenset({"knn", "svm"})
SUBSAMPLE_ROWS = 100_000


@dataclass(frozen=True)
class Spec:
    """One (model, strategy) combination to train."""

    model: str
    strategy: str

    @property
    def subsampled(self) -> bool:
        """Whether this model is trained on the stratified subsample."""
        return self.model in SUBSAMPLED_MODELS


def supports(model: str, strategy: str) -> bool:
    """KNN has no class-weight option, so (knn, class_weight) is not a valid combination."""
    return not (model == "knn" and strategy == "class_weight")


def all_specs() -> list[Spec]:
    """Every valid (model, strategy) pair plus the soft-voting ensemble with undersampling."""
    specs = [Spec(m, s) for m in MODELS for s in STRATEGIES if supports(m, s)]
    return specs + [Spec(ENSEMBLE, "undersample")]


def _classifier(model: str, weighted: bool, pos_weight: float):
    """Unfitted classifier. ``weighted`` turns on class weights (scale_pos_weight for XGBoost)."""
    cw = "balanced" if weighted else None
    if model == "logreg":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED)
    if model == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if model == "svm":
        # Linear SVM with Platt (sigmoid) calibration for probabilities: RBF SVC with
        # probability estimates is impractical at 100k+ rows across all strategies.
        svc = LinearSVC(class_weight=cw, max_iter=5000, random_state=SEED)
        return CalibratedClassifierCV(svc, method="sigmoid", cv=3)
    if model == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEED)
    if model == "random_forest":
        return RandomForestClassifier(n_estimators=100, class_weight=cw, n_jobs=-1, random_state=SEED)
    if model == "xgboost":
        return XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=SEED, eval_metric="aucpr",
            scale_pos_weight=pos_weight if weighted else 1.0,
        )
    if model == ENSEMBLE:
        return VotingClassifier(
            estimators=[(m, _classifier(m, False, 1.0))
                        for m in ("logreg", "decision_tree", "random_forest", "xgboost")],
            voting="soft",
        )
    raise ValueError(f"Unknown model: {model}")


def _sampler(strategy: str):
    if strategy == "smote":
        return SMOTE(random_state=SEED)
    if strategy == "undersample":
        return RandomUnderSampler(random_state=SEED)
    if strategy in ("none", "class_weight"):
        return None
    raise ValueError(f"Unknown strategy: {strategy}")


def build_pipeline(spec: Spec, y_train) -> Pipeline:
    """Build the unfitted pipeline for ``spec``. ``y_train`` sets XGBoost's scale_pos_weight."""
    if not supports(spec.model, spec.strategy):
        raise ValueError(f"{spec.model} does not support {spec.strategy}")
    y = np.asarray(y_train)
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    steps = [("scale", StandardScaler())]
    sampler = _sampler(spec.strategy)
    if sampler is not None:
        steps.append(("sample", sampler))
    steps.append(("clf", _classifier(spec.model, spec.strategy == "class_weight", pos_weight)))
    return Pipeline(steps)
