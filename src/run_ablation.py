"""Ablation of the fusion layer and the main comparison of the project's models, with bootstrap confidence intervals.

Usage: python -m src.run_ablation

Needs the saved agents and fusion (``run_agents``, ``run_graph_agent``, ``run_fusion``) and the Phase 1 baseline model.

1. Ablation: the fusion layer is refitted (same rule and form as ``run_fusion``: agents recalibrated on the earlier half of
   validation, logistic regression on the later half) for every combination of the three agents.
2. Comparison on test of four models: the best IEEE-style baseline (the best model of the Phase 1 grid, chosen by validation
   PR-AUC), XGBoost with the engineered features, the graph agent, and the Sentinel fusion.
3. 95% bootstrap intervals for PR-AUC from 1000 resamples of the test set: by card (all transactions of a card are drawn together;
   the primary interval) and by transaction (shown for comparison); paired intervals for differences between models.

The threshold of every model is the best-F1 threshold on the later half of validation, applied to test. Every re-scored model is
checked against the number already published in the earlier tables, and the run stops if one differs.

Writes results/tables/p2_ablation.csv, p2_ablation_weights.csv, p2_comparison.csv, p2_comparison_differences.csv and the figures
results/figures/p2_ablation.png, p2_comparison_pr_curves.png, p2_comparison_confusion.png.
"""

from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.bootstrap import (  # noqa: E402
    RankedScores,
    bootstrap_average_precision,
    percentile_interval,
    recall_at_precision,
)
from src.evaluation.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from src.evaluation.plots import plot_ablation, plot_confusion_matrices, plot_pr_curves  # noqa: E402
from src.features.basic import SPARKOV_BASIC, load_xy  # noqa: E402
from src.features.build import ALL_FEATURES, ENGINEERED_FEATURES  # noqa: E402
from src.fusion.stacking import AGENTS, fit_fusion, split_validation_by_time  # noqa: E402
from src.models.baselines import Spec, build_pipeline  # noqa: E402
from src.run_fusion import FUSION_DIR, raw_scores  # noqa: E402
from src.run_graph_agent import load_frames  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

N_BOOT = 1000
MATURE_MIN_HISTORY = 100
ALL_ROWS = "all test rows"
MATURE_ROWS = f"test rows, card has >= {MATURE_MIN_HISTORY} earlier transactions"
CHECK_TOLERANCE = 1e-6
ABLATION_CSV = config.TABLES_DIR / "p2_ablation.csv"
ABLATION_WEIGHTS_CSV = config.TABLES_DIR / "p2_ablation_weights.csv"
COMPARISON_CSV = config.TABLES_DIR / "p2_comparison.csv"
DIFFERENCES_CSV = config.TABLES_DIR / "p2_comparison_differences.csv"
FIG_ABLATION = config.FIGURES_DIR / "p2_ablation.png"
FIG_CURVES = config.FIGURES_DIR / "p2_comparison_pr_curves.png"
FIG_CONFUSION = config.FIGURES_DIR / "p2_comparison_confusion.png"

COMBINATIONS: list[tuple[str, str, tuple[str, ...]]] = [
    ("all_three", "all three agents", ("graph", "behaviour", "temporal")),
    ("without_graph", "without graph", ("behaviour", "temporal")),
    ("without_behaviour", "without behaviour", ("graph", "temporal")),
    ("without_temporal", "without temporal", ("graph", "behaviour")),
    ("graph_alone", "graph alone", ("graph",)),
    ("behaviour_alone", "behaviour alone", ("behaviour",)),
    ("temporal_alone", "temporal alone", ("temporal",)),
]
PAIRS = [("sentinel_fusion", "xgboost_engineered"), ("sentinel_fusion", "graph_agent"), ("graph_agent", "xgboost_engineered"),
         ("xgboost_engineered", "ieee_baseline"), ("sentinel_fusion", "ieee_baseline")]


# ---------------------------------------------------------------------------- scoring the comparison models

def ieee_baseline_scores(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, np.ndarray], str]:
    """Scores of the saved best Phase 1 baseline on validation and test, and a description of it."""
    meta = json.loads((config.MODELS_DIR / "baselines" / "sparkov_best.json").read_text(encoding="utf-8"))
    pipe = joblib.load(config.MODELS_DIR / "baselines" / "sparkov_best.joblib")
    out = {}
    for split in ("val", "test"):
        data = load_xy("sparkov", split)
        if not np.array_equal(data.y, frames[split]["is_fraud"].to_numpy()):
            raise ValueError(f"{split}: baseline rows are not in the order of the feature file")
        out[split] = pipe.predict_proba(data.X)[:, 1]
    name = f"{meta['model'].replace('_', ' ')} with {meta['strategy'].replace('_', ' ')} on the {len(SPARKOV_BASIC)} basic features (best of the Phase 1 grid by validation PR-AUC)"
    return out, name


def xgboost_engineered_scores(frames: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Class-weighted XGBoost on the basic and engineered features, with the Phase 1 pipeline (refitted; about 15 s)."""
    train = frames["train"]
    y = train["is_fraud"].to_numpy()
    pipe = build_pipeline(Spec("xgboost", "class_weight"), y).fit(train[list(ALL_FEATURES)].to_numpy("float64"), y)
    return {s: pipe.predict_proba(frames[s][list(ALL_FEATURES)].to_numpy("float64"))[:, 1] for s in ("val", "test")}


def fusion_for(agents: tuple[str, ...], raw: dict, val: pd.DataFrame, transform: str, interactions: bool):
    """Refit the fusion on a subset of agents; returns the model and its scores on the later half of validation and on test."""
    model = fit_fusion(raw["val"], val["is_fraud"].to_numpy(), val["trans_time"], transform=transform, interactions=interactions, agents=agents)
    _, late, _ = split_validation_by_time(val["trans_time"])
    return model, model.score({a: raw["val"][a][late] for a in agents}), model.score(raw["test"])


# ---------------------------------------------------------------------------- metrics

def metric_rows(y_late: np.ndarray, s_late: np.ndarray, test: pd.DataFrame, s_test: np.ndarray) -> tuple[float, list[dict]]:
    """Test metrics on all rows and on long-history cards at the threshold chosen on the later half of validation."""
    threshold = best_f1_threshold(y_late, s_late)
    y = test["is_fraud"].to_numpy()
    mature = (test["card_txn_count"] >= MATURE_MIN_HISTORY).to_numpy()
    rows = []
    for label, mask in ((ALL_ROWS, np.ones(len(y), bool)), (MATURE_ROWS, mature)):
        m = compute_metrics(y[mask], s_test[mask], threshold)
        rows.append({"eval_rows": label, **m, "recall_at_80_precision": recall_at_precision(y[mask], s_test[mask], 0.8),
                     "val_pr_auc": float(average_precision_score(y_late, s_late))})
    return threshold, rows


def check_published(name: str, pr_auc: float, expected: float) -> None:
    """Stop if a re-scored model does not reproduce the PR-AUC already published in an earlier table."""
    if abs(pr_auc - expected) > CHECK_TOLERANCE:
        raise ValueError(f"{name}: PR-AUC {pr_auc:.6f} here, {expected:.6f} in the earlier table")
    logger.info("%s reproduces the published PR-AUC %.4f", name, expected)


def published_values(chosen_method: str) -> dict[str, float]:
    """PR-AUC of the four comparison models as published earlier (all test rows, validation-chosen threshold rule)."""
    t = config.TABLES_DIR
    base = pd.read_csv(t / "p1_baselines.csv")
    base = base[(base["dataset"] == "sparkov") & (base["threshold_rule"] == "val_best_f1")].sort_values("val_pr_auc", ascending=False).iloc[0]
    feat = pd.read_csv(t / "p1_features.csv")
    feat = feat[(feat["feature_set"] == "basic+engineered") & (feat["eval_rows"] == ALL_ROWS) & (feat["threshold_rule"] == "val_best_f1")].iloc[0]
    graph = pd.read_csv(t / "p2_graph_agent.csv")
    graph = graph[(graph["variant"] == "d") & (graph["eval_rows"] == ALL_ROWS) & (graph["threshold_rule"] == "val_best_f1")].iloc[0]
    fusion = pd.read_csv(t / "p2_fusion.csv")
    fusion = fusion[(fusion["method"] == chosen_method) & (fusion["eval_rows"] == ALL_ROWS) & (fusion["threshold_rule"] == "val_best_f1")].iloc[0]
    return {"ieee_baseline": float(base["pr_auc"]), "xgboost_engineered": float(feat["pr_auc"]), "graph_agent": float(graph["pr_auc"]),
            "sentinel_fusion": float(fusion["pr_auc"])}


def main() -> None:
    """Run the ablation and the comparison and write the tables and figures."""
    setup_logging()
    config.set_seed()
    frames = load_frames()
    val, test = frames["val"], frames["test"]
    y_val, y_test = val["is_fraud"].to_numpy(), test["is_fraud"].to_numpy()
    _, late, _ = split_validation_by_time(val["trans_time"])
    y_late = y_val[late]
    raw, _ = raw_scores(frames)
    settings = json.loads((FUSION_DIR / "weights.json").read_text(encoding="utf-8"))
    transform, interactions, chosen = settings["transform"], bool(settings["interactions"]), settings["variant"]

    # ---- scores of every model: (scores on the later half of validation, scores on test)
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ablation_models = {}
    for key, _, agents in COMBINATIONS:
        model, s_late, s_test = fusion_for(agents, raw, val, transform, interactions)
        scores[key], ablation_models[key] = (s_late, s_test), model
    ieee, ieee_description = ieee_baseline_scores(frames)
    xgb = xgboost_engineered_scores(frames)
    comparison = {
        "ieee_baseline": ("IEEE-style baseline", ieee_description, ieee["val"][late], ieee["test"]),
        "xgboost_engineered": ("XGBoost + engineered features", f"class-weighted XGBoost on the {len(SPARKOV_BASIC)} basic and {len(ENGINEERED_FEATURES)} engineered features (Phase 1 pipeline)",
                               xgb["val"][late], xgb["test"]),
        "graph_agent": ("Graph agent", "XGBoost on the tabular features, the graph features and the GNN embeddings (raw score)", raw["val"]["graph"][late], raw["test"]["graph"]),
        "sentinel_fusion": ("Sentinel fusion", "logistic regression on the logits of the three recalibrated agent risks", *scores["all_three"]),
    }
    for key, (_, _, s_late, s_test) in comparison.items():
        scores[key] = (s_late, s_test)

    published = published_values(chosen)
    for key in comparison:
        check_published(key, float(average_precision_score(y_test, scores[key][1])), published[key])

    # ---- bootstrap on the test set, all models on the same resamples
    ranked = {k: RankedScores(y_test, s[1]) for k, s in scores.items()}
    for k, r in ranked.items():
        if abs(r.average_precision() - average_precision_score(y_test, scores[k][1])) > 1e-9:
            raise ValueError(f"fast average precision disagrees with scikit-learn for {k}")
    cards = pd.factorize(test["cc_num"])[0]
    logger.info("Bootstrapping %d resamples by card (%d cards) for %d models", N_BOOT, cards.max() + 1, len(ranked))
    by_card = bootstrap_average_precision(ranked, len(test), cards, N_BOOT)
    by_row = bootstrap_average_precision({k: ranked[k] for k in comparison}, len(test), None, N_BOOT)

    # ---- tables
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows, comparison_rows, confusion = [], [], []
    full_pr = float(average_precision_score(y_test, scores["all_three"][1]))
    for key, label, agents in COMBINATIONS:
        threshold, metric = metric_rows(y_late, scores[key][0], test, scores[key][1])
        lo, hi = percentile_interval(by_card[key])
        d_lo, d_hi = percentile_interval(by_card[key] - by_card["all_three"])
        for m in metric:
            first = m["eval_rows"] == ALL_ROWS
            rows.append({"combination": key, "label": label, "agents": "+".join(agents), "n_agents": len(agents), **m, "threshold": threshold,
                         "pr_auc_ci_low": lo if first else np.nan, "pr_auc_ci_high": hi if first else np.nan,
                         "diff_vs_all_three": (m["pr_auc"] - full_pr) if first else np.nan, "diff_ci_low": d_lo if first else np.nan,
                         "diff_ci_high": d_hi if first else np.nan})
    for key, (label, description, s_late, s_test) in comparison.items():
        threshold, metric = metric_rows(y_late, s_late, test, s_test)
        lo, hi = percentile_interval(by_card[key])
        lo_r, hi_r = percentile_interval(by_row[key])
        for m in metric:
            first = m["eval_rows"] == ALL_ROWS
            comparison_rows.append({"model": key, "label": label, "description": description, **m, "threshold": threshold,
                                    "pr_auc_ci_low": lo if first else np.nan, "pr_auc_ci_high": hi if first else np.nan,
                                    "pr_auc_ci_low_rows": lo_r if first else np.nan, "pr_auc_ci_high_rows": hi_r if first else np.nan})
        m0 = metric[0]
        confusion.append({"title": label, "threshold": threshold, "tn": m0["tn"], "fp": m0["fp"], "fn": m0["fn"], "tp": m0["tp"]})
    diff_rows = []
    for a, b in PAIRS:
        d_card, d_row = by_card[a] - by_card[b], by_row[a] - by_row[b]
        lo, hi = percentile_interval(d_card)
        lo_r, hi_r = percentile_interval(d_row)
        diff_rows.append({"comparison": f"{a} minus {b}", "pr_auc_a": float(average_precision_score(y_test, scores[a][1])),
                          "pr_auc_b": float(average_precision_score(y_test, scores[b][1])),
                          "difference": float(average_precision_score(y_test, scores[a][1]) - average_precision_score(y_test, scores[b][1])),
                          "ci_low": lo, "ci_high": hi, "interval_excludes_zero": bool(lo > 0 or hi < 0),
                          "ci_low_rows": lo_r, "ci_high_rows": hi_r, "interval_excludes_zero_rows": bool(lo_r > 0 or hi_r < 0)})

    ablation = pd.DataFrame(rows)
    ablation.to_csv(ABLATION_CSV, index=False)
    pd.concat([ablation_models[k].weights().assign(combination=k) for k, _, _ in COMBINATIONS], ignore_index=True)[["combination", "feature", "weight"]].to_csv(ABLATION_WEIGHTS_CSV, index=False)
    pd.DataFrame(comparison_rows).to_csv(COMPARISON_CSV, index=False)
    pd.DataFrame(diff_rows).to_csv(DIFFERENCES_CSV, index=False)

    # ---- figures
    first = ablation[ablation["eval_rows"] == ALL_ROWS].sort_values("pr_auc", ascending=False).rename(columns={"pr_auc_ci_low": "ci_low", "pr_auc_ci_high": "ci_high"})
    fig = plot_ablation(first[["label", "pr_auc", "ci_low", "ci_high", "recall_at_80_precision", "f1"]], "all three agents")
    fig.savefig(FIG_ABLATION, dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plot_pr_curves([(comparison[k][0], y_test, scores[k][1]) for k in comparison], "Test set: the four comparison models (PR curves)")
    fig.savefig(FIG_CURVES, dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plot_confusion_matrices(confusion, "Confusion matrices on the test set (threshold: best F1 on the later half of validation)")
    fig.savefig(FIG_CONFUSION, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s, %s, %s, %s and 3 figures", ABLATION_CSV.name, ABLATION_WEIGHTS_CSV.name, COMPARISON_CSV.name, DIFFERENCES_CSV.name)

    cmp_ = pd.DataFrame(comparison_rows)
    print(cmp_[cmp_["eval_rows"] == ALL_ROWS][["model", "precision", "recall", "f1", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "recall_at_80_precision"]].round(4).to_string(index=False))
    print(first[["label", "pr_auc", "ci_low", "ci_high", "recall_at_80_precision", "f1", "diff_vs_all_three"]].round(4).to_string(index=False))
    print(pd.DataFrame(diff_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
