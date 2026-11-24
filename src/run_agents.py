"""Fit the behaviour and temporal agents, save them, and write their scores and metrics.

Usage: python -m src.run_agents

Reads data/processed/features_{train,val,test}.parquet (run src.run_features first). Writes:
  models/agents/{behaviour,temporal}.joblib
  data/processed/agent_scores_{val,test}.parquet   (trans_num, behaviour_risk, temporal_risk, is_fraud)
  results/tables/p1_agents.csv, p1_agent_importance.csv, p1_agent_iforest.csv, p1_agent_correlation.csv

Scores are produced by the agents *reloaded from disk*, so the saved files are what gets evaluated.
Validation scores are calibrated with an isotonic regression fit on those same validation rows, so
validation metrics computed from them are optimistic; use the test scores for evaluation.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config
from src.agents.base import Agent
from src.agents.behaviour_agent import BEHAVIOUR_FEATURES, BehaviourAgent
from src.agents.temporal_agent import TemporalAgent
from src.agents.xgb_agent import XGBRiskAgent
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.features.build import SPLITS, features_path
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

AGENTS_DIR = config.MODELS_DIR / "agents"
AGENTS_CSV = config.TABLES_DIR / "p1_agents.csv"
IMPORTANCE_CSV = config.TABLES_DIR / "p1_agent_importance.csv"
IFOREST_CSV = config.TABLES_DIR / "p1_agent_iforest.csv"
CORRELATION_CSV = config.TABLES_DIR / "p1_agent_correlation.csv"
MATURE_MIN_HISTORY = 100
ALL_ROWS = "all test rows"
MATURE_ROWS = f"test rows, card has >= {MATURE_MIN_HISTORY} earlier transactions"
ANOMALY_NAME = "isolation_forest_anomaly_score (test, alone)"
SCORE_COLUMNS = {"behaviour": "behaviour_risk", "temporal": "temporal_risk"}
COLUMNS = ["agent", "n_inputs", "eval_rows", "threshold_rule", "threshold", "precision", "recall", "f1",
           "roc_auc", "pr_auc", "pr_auc_uncalibrated", "brier", "brier_uncalibrated", "mean_risk",
           "fraud_rate", "train_s", "tn", "fp", "fn", "tp"]


def agent_scores_path(split: str):
    """Path of ``data/processed/agent_scores_<split>.parquet``."""
    return config.PROCESSED_DIR / f"agent_scores_{split}.parquet"


def agent_path(name: str):
    """Path of a saved agent, ``models/agents/<name>.joblib``."""
    return AGENTS_DIR / f"{name}.joblib"


def build_agents() -> list[XGBRiskAgent]:
    """The agents of this step, unfitted."""
    return [BehaviourAgent(), TemporalAgent()]


def evaluation_rows(agent: XGBRiskAgent, val: pd.DataFrame, test: pd.DataFrame, val_raw, test_raw) -> list[dict]:
    """Test metrics of one agent: all rows and mature-card rows, at 0.5 and at the validation best-F1 threshold."""
    val_cal, test_cal = agent.calibrate(val_raw), agent.calibrate(test_raw)
    tuned = best_f1_threshold(val["is_fraud"], val_cal)
    y = test["is_fraud"].to_numpy()
    mature = (test["card_txn_count"] >= MATURE_MIN_HISTORY).to_numpy()
    rows = []
    for label, mask in ((ALL_ROWS, np.ones(len(y), bool)), (MATURE_ROWS, mature)):
        for rule, thr in (("fixed_0.5", 0.5), ("val_best_f1", tuned)):
            m = compute_metrics(y[mask], test_cal[mask], thr)
            rows.append({
                "agent": agent.name, "n_inputs": len(agent.matrix_columns), "eval_rows": label,
                "threshold_rule": rule, **m,
                "pr_auc_uncalibrated": float(average_precision_score(y[mask], test_raw[mask])),
                "brier": float(brier_score_loss(y[mask], test_cal[mask])),
                "brier_uncalibrated": float(brier_score_loss(y[mask], test_raw[mask])),
                "mean_risk": float(test_cal[mask].mean()), "fraud_rate": float(y[mask].mean()),
                "train_s": round(agent.fit_seconds, 2),
            })
    return rows


def importance_rows(agent: XGBRiskAgent) -> list[dict]:
    """Gain-based importance of each XGBoost input of ``agent`` (0 for inputs never used in a split)."""
    booster = agent.model.get_booster()
    names = {f"f{i}": c for i, c in enumerate(agent.matrix_columns)}
    gain = {names[k]: v for k, v in booster.get_score(importance_type="gain").items()}
    total = {names[k]: v for k, v in booster.get_score(importance_type="total_gain").items()}
    g = pd.Series({c: gain.get(c, 0.0) for c in agent.matrix_columns})
    t = pd.Series({c: total.get(c, 0.0) for c in agent.matrix_columns})
    return [{"agent": agent.name, "feature": c, "gain": g[c], "gain_share": g[c] / g.sum(),
             "total_gain_share": t[c] / t.sum()} for c in agent.matrix_columns]


def iforest_row(agent: BehaviourAgent, test: pd.DataFrame) -> dict:
    """Test ROC-AUC and PR-AUC of the Isolation Forest anomaly score used on its own (no labels used to fit it)."""
    s = agent.anomaly_score(test)
    y = test["is_fraud"].to_numpy()
    return {"score": ANOMALY_NAME, "roc_auc": float(roc_auc_score(y, s)),
            "pr_auc": float(average_precision_score(y, s)), "fraud_rate": float(y.mean())}


def main() -> None:
    """Fit, save, reload and evaluate both agents; write scores and the metrics table."""
    setup_logging()
    config.set_seed()
    needed = sorted({"trans_num", "is_fraud", "card_txn_count",
                     *BEHAVIOUR_FEATURES, *TemporalAgent().feature_columns})
    data = {s: pd.read_parquet(features_path(s), columns=needed) for s in SPLITS}

    fitted = []
    for agent in build_agents():
        agent.fit(data["train"], data["val"])
        agent.save(agent_path(agent.name))
        fitted.append(type(agent).load(agent_path(agent.name)))  # evaluate what was saved
        logger.info("Saved %s", agent_path(agent.name))

    scores = {s: pd.DataFrame({"trans_num": data[s]["trans_num"].to_numpy()}) for s in ("val", "test")}
    metric_rows, importance = [], []
    for agent in fitted:
        raw = {s: agent.raw_score(data[s]) for s in ("val", "test")}
        for s in ("val", "test"):
            scores[s][SCORE_COLUMNS[agent.name]] = agent.calibrate(raw[s])
        metric_rows += evaluation_rows(agent, data["val"], data["test"], raw["val"], raw["test"])
        importance += importance_rows(agent)
        if isinstance(agent, BehaviourAgent):
            pd.DataFrame([iforest_row(agent, data["test"])]).to_csv(IFOREST_CSV, index=False)

    for s in ("val", "test"):
        scores[s]["is_fraud"] = data[s]["is_fraud"].to_numpy()
        scores[s].to_parquet(agent_scores_path(s), index=False)
        logger.info("Wrote %s (%d rows)", agent_scores_path(s).name, len(scores[s]))

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    risks = scores["test"][list(SCORE_COLUMNS.values())]
    pd.DataFrame([{"split": "test", "pair": " vs ".join(risks.columns),
                   "spearman": float(risks.corr(method="spearman").iloc[0, 1]),
                   "pearson": float(risks.corr(method="pearson").iloc[0, 1])}]).to_csv(CORRELATION_CSV, index=False)
    pd.DataFrame(metric_rows)[COLUMNS].to_csv(AGENTS_CSV, index=False)
    pd.DataFrame(importance).to_csv(IMPORTANCE_CSV, index=False)
    logger.info("Wrote %s, %s, %s", AGENTS_CSV.name, IMPORTANCE_CSV.name, IFOREST_CSV.name)


if __name__ == "__main__":
    main()
