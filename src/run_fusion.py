"""Fusion of the graph, behaviour and temporal agents.

Usage: python -m src.run_fusion

Needs the saved agents (``run_agents``, ``run_graph_agent``), the feature files and the agent score files.

Following the project rule, the validation period is split by time: the earlier half recalibrates each agent's raw
score, the later half fits the logistic-regression meta-learner and chooses every method's threshold, and the test
period is only scored. The fused model is compared on test with each agent alone, the best single agent (chosen on
the later half of validation), the average and the maximum of the agents' risks. Risk bands are set from validation.

Writes results/tables/p2_fusion.csv, p2_fusion_weights.csv, p2_fusion_split.csv, p2_fusion_bands.csv,
results/figures/p2_fusion_weights.png, models/fusion/{fusion_lr.joblib, weights.json, bands.json} and
data/processed/fused_test.parquet.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src import config  # noqa: E402
from src.agents.behaviour_agent import BehaviourAgent  # noqa: E402
from src.agents.graph_agent import GraphAgent  # noqa: E402
from src.agents.temporal_agent import TemporalAgent  # noqa: E402
from src.evaluation.eda import GRID, TEXT_PRIMARY, TEXT_SECONDARY, apply_style  # noqa: E402
from src.evaluation.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from src.evaluation.plots import SERIES_COLORS  # noqa: E402
from src.fusion.risk_bands import DEFAULT_TARGETS, assign_bands, band_table, choose_thresholds, save_bands  # noqa: E402
from src.fusion.stacking import (  # noqa: E402
    AGENTS,
    FusionModel,
    average_risk,
    best_single_agent,
    fit_fusion,
    max_risk,
    select_variant,
    split_validation_by_time,
)
from src.run_agents import agent_path, agent_scores_path  # noqa: E402
from src.run_graph_agent import load_frames  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

FUSION_DIR = config.MODELS_DIR / "fusion"
RESULTS_CSV = config.TABLES_DIR / "p2_fusion.csv"
WEIGHTS_CSV = config.TABLES_DIR / "p2_fusion_weights.csv"
SPLIT_CSV = config.TABLES_DIR / "p2_fusion_split.csv"
BANDS_CSV = config.TABLES_DIR / "p2_fusion_bands.csv"
SELECTION_CSV = config.TABLES_DIR / "p2_fusion_selection.csv"
DIAGNOSTICS_CSV = config.TABLES_DIR / "p2_fusion_diagnostics.csv"
FIGURE = config.FIGURES_DIR / "p2_fusion_weights.png"
FUSED_TEST = config.PROCESSED_DIR / "fused_test.parquet"
MATURE_MIN_HISTORY = 100
ALL_ROWS = "all test rows"
MATURE_ROWS = f"test rows, card has >= {MATURE_MIN_HISTORY} earlier transactions"
AGENT_CLASSES = {"graph": GraphAgent, "behaviour": BehaviourAgent, "temporal": TemporalAgent}
# (key, transform, interactions, description). The variant with the best cross-validated PR-AUC on the later half of validation is
# the one that is saved and used; the others are shown for information.
FUSION_VARIANTS = [
    ("fusion_lr", "prob", False, "Logistic regression on the three recalibrated risks"),
    ("fusion_lr_logit", "logit", False, "Logistic regression on the logits of the three recalibrated risks"),
    ("fusion_lr_interactions", "prob", True, "Logistic regression on the three risks plus their pairwise products"),
]
COLUMNS = ["method", "role", "description", "eval_rows", "threshold_rule", "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc",
           "val_pr_auc", "tn", "fp", "fn", "tp"]


def raw_scores(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Raw score of every agent on validation and test rows, from the saved agents.

    Also checks that each agent's own calibrator turns them back into the stored ``agent_scores`` columns.
    """
    agents = {name: AGENT_CLASSES[name].load(agent_path(name)) for name in AGENTS}
    raw = {split: {name: agents[name].raw_score(frames[split]) for name in AGENTS} for split in ("val", "test")}
    for split in ("val", "test"):
        stored = pd.read_parquet(agent_scores_path(split))
        for name in AGENTS:
            gap = float(np.abs(agents[name].calibrate(raw[split][name]) - stored[f"{name}_risk"].to_numpy()).max())
            if gap > 1e-6:
                raise ValueError(f"{name} agent on {split}: recomputed scores differ from agent_scores by {gap:.2e}; rerun the agents")
    return raw, agents


def method_rows(method: str, role: str, description: str, s_late: np.ndarray, y_late: np.ndarray, s_test: np.ndarray,
                test: pd.DataFrame) -> list[dict]:
    """Test metrics of one method; thresholds are chosen on the later half of validation (all rows there)."""
    tuned = best_f1_threshold(y_late, s_late)
    y = test["is_fraud"].to_numpy()
    mature = (test["card_txn_count"] >= MATURE_MIN_HISTORY).to_numpy()
    rows = []
    for label, mask in ((ALL_ROWS, np.ones(len(y), bool)), (MATURE_ROWS, mature)):
        for rule, thr in (("fixed_0.5", 0.5), ("val_best_f1", tuned)):
            rows.append({"method": method, "role": role, "description": description, "eval_rows": label, "threshold_rule": rule,
                         **compute_metrics(y[mask], s_test[mask], thr), "val_pr_auc": float(average_precision_score(y_late, s_late))})
    return rows


def calibration_diagnostics(raw: dict[str, dict[str, np.ndarray]], y_val: np.ndarray, y_test: np.ndarray, early: np.ndarray) -> pd.DataFrame:
    """Test PR-AUC of each agent with no calibration, isotonic and sigmoid (Platt) calibration fitted on the earlier half.

    Calibration is monotone, so it cannot change a ranking in principle; isotonic regression fitted on few positives produces
    plateaus (ties), which can cost ranking resolution. Sigmoid calibration cannot create ties.
    """
    rows = []
    for a in AGENTS:
        eps = 1e-7
        logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))  # noqa: E731
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw["val"][a][early], y_val[early])
        sig = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw["val"][a][early]).reshape(-1, 1), y_val[early])
        treated = {"none (raw score)": raw["test"][a], "isotonic, earlier half": iso.predict(raw["test"][a]),
                   "sigmoid, earlier half": sig.predict_proba(logit(raw["test"][a]).reshape(-1, 1))[:, 1]}
        for name, scores in treated.items():
            rows.append({"agent": a, "calibration": name, "distinct_test_scores": int(len(np.unique(scores))),
                         "test_pr_auc": float(average_precision_score(y_test, scores))})
    return pd.DataFrame(rows)


def split_rows(times: pd.Series, y: np.ndarray, early: np.ndarray, late: np.ndarray) -> pd.DataFrame:
    """The two halves of validation: rows, fraud and period."""
    rows = []
    for name, use, mask in (("earlier half", "recalibrates the agents", early), ("later half", "fits the fusion layer, sets thresholds", late)):
        rows.append({"half": name, "used_for": use, "rows": int(mask.sum()), "fraud": int(y[mask].sum()), "fraud_rate": float(y[mask].mean()),
                     "start": times[mask].min(), "end": times[mask].max()})
    return pd.DataFrame(rows)


def plot_weights(on_risks: FusionModel, on_logits: FusionModel, chosen: str):
    """Bar charts of the learned weights: on the risks (left) and on the logits of the risks (right); the selected model is marked."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    mark = {"fusion_lr": " (selected)" if chosen == "fusion_lr" else "", "fusion_lr_logit": " (selected)" if chosen == "fusion_lr_logit" else ""}
    for ax, model, title, unit in ((axes[0], on_risks, "Weights on the recalibrated risks (0 to 1)" + mark["fusion_lr"], "per unit of risk"),
                                   (axes[1], on_logits, "Weights on the logits of the risks" + mark["fusion_lr_logit"], "per unit of logit")):
        w = model.weights()
        agents = w[w["feature"] != "intercept"]
        colors = [SERIES_COLORS[i] for i in range(len(agents))]
        ax.bar(agents["feature"], agents["weight"], color=colors, width=0.6)
        for x, v in enumerate(agents["weight"]):
            ax.text(x, v + (0.02 * agents["weight"].abs().max()) * (1 if v >= 0 else -1), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", color=TEXT_PRIMARY, fontsize=10)
        ax.axhline(0, color=GRID, linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(f"weight on the log-odds ({unit})")
        ax.set_xlabel(f"intercept {float(w.loc[w['feature'] == 'intercept', 'weight'].iloc[0]):.2f}", color=TEXT_SECONDARY)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    fig.suptitle("Fusion weights (logistic regression fitted on the later half of validation)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def main() -> None:
    """Fit the fusion layer, compare it with the baselines, and write the model, tables, figure and fused test scores."""
    setup_logging()
    config.set_seed()
    frames = load_frames()
    val, test = frames["val"], frames["test"]
    raw, _ = raw_scores(frames)
    y_val, y_test = val["is_fraud"].to_numpy(), test["is_fraud"].to_numpy()
    early, late, boundary = split_validation_by_time(val["trans_time"])
    logger.info("Validation split at %s: %d rows to recalibrate the agents, %d to fit fusion", boundary, early.sum(), late.sum())
    if not val["trans_time"][early].max() < val["trans_time"][late].min():
        raise ValueError("the calibration half must end before the fusion half starts")

    selection = select_variant(raw["val"], y_val, val["trans_time"], {key: (t, i) for key, t, i, _ in FUSION_VARIANTS})
    chosen = str(selection.loc[selection["selected"], "variant"].iloc[0])
    logger.info("Selected %s by cross-validated PR-AUC on the later half of validation", chosen)
    models = {key: fit_fusion(raw["val"], y_val, val["trans_time"], transform=t, interactions=i) for key, t, i, _ in FUSION_VARIANTS}
    primary = models[chosen]
    risks_val, risks_test = primary.risks(raw["val"]), primary.risks(raw["test"])
    risks_late = {a: r[late] for a, r in risks_val.items()}
    y_late = y_val[late]

    rows = []
    for a in AGENTS:
        rows += method_rows(f"agent_{a}", "baseline", f"{a} agent alone (recalibrated)", risks_late[a], y_late, risks_test[a], test)
    best = best_single_agent(risks_late, y_late)
    rows += method_rows("best_single_agent", "baseline", f"best single agent on the later half of validation: {best}", risks_late[best], y_late, risks_test[best], test)
    rows += method_rows("average", "baseline", "mean of the three recalibrated risks", average_risk(risks_late), y_late, average_risk(risks_test), test)
    rows += method_rows("max", "baseline", "maximum of the three recalibrated risks", max_risk(risks_late), y_late, max_risk(risks_test), test)
    fused = {}
    for key, _, _, description in FUSION_VARIANTS:
        s_late, s_test = models[key].score({a: raw["val"][a][late] for a in AGENTS}), models[key].score(raw["test"])
        rows += method_rows(key, "primary (selected on validation)" if key == chosen else "variant (not selected)", description, s_late, y_late, s_test, test)
        fused[key] = (s_late, s_test)
    table = pd.DataFrame(rows)[COLUMNS]

    # risk bands from the later half of validation, applied to test
    final_late, final_test = fused[chosen]
    thresholds = choose_thresholds(y_late, final_late, DEFAULT_TARGETS)
    bands_test = assign_bands(final_test, thresholds)
    bands = pd.concat([band_table(y_late, final_late, thresholds).assign(split="validation (later half)"),
                       band_table(y_test, final_test, thresholds).assign(split="test")], ignore_index=True)
    bands = bands.assign(threshold_from=bands["band"].map({"Critical": thresholds["critical"], "High": thresholds["high"], "Medium": thresholds["medium"], "Low": 0.0}))

    # write everything
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_CSV, index=False)
    pd.concat([m.weights().assign(variant=k) for k, m in models.items()], ignore_index=True)[["variant", "feature", "weight"]].to_csv(WEIGHTS_CSV, index=False)
    split_rows(val["trans_time"], y_val, early, late).to_csv(SPLIT_CSV, index=False)
    selection.to_csv(SELECTION_CSV, index=False)
    calibration_diagnostics(raw, y_val, y_test, early).to_csv(DIAGNOSTICS_CSV, index=False)
    bands[["split", "band", "threshold_from", "rows", "fraud", "fraud_rate", "share_of_fraud"]].to_csv(BANDS_CSV, index=False)
    model_path = primary.save(FUSION_DIR / "fusion_lr.joblib")
    weights = primary.weights().set_index("feature")["weight"]
    (FUSION_DIR / "weights.json").write_text(json.dumps({
        "model": "logistic regression on the recalibrated risks", "variant": chosen, "selected_by": "cross-validated PR-AUC on the later half of validation", "inputs": list(AGENTS), "transform": primary.transform, "interactions": primary.interactions,
        "weights": {k: float(v) for k, v in weights.items() if k != "intercept"}, "intercept": float(weights["intercept"]),
        "calibrators_fitted_on": f"validation rows before {boundary}", "meta_learner_fitted_on": f"validation rows from {boundary}",
        "calibration_end": str(primary.calibration_end), "fusion_start": str(primary.fusion_start)}, indent=1), encoding="utf-8", newline="\n")
    save_bands(FUSION_DIR / "bands.json", thresholds, DEFAULT_TARGETS,
               {"fitted_on": "later half of validation", "validation_boundary": str(boundary), "fusion_rows": int(late.sum()),
                "score": "final_risk of models/fusion/fusion_lr.joblib"})
    fig = plot_weights(models["fusion_lr"], models["fusion_lr_logit"], chosen)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame({"trans_num": test["trans_num"].to_numpy(), "is_fraud": y_test, "final_risk": final_test, "risk_band": bands_test,
                  **{f"{a}_risk_recal": risks_test[a] for a in AGENTS}}).to_parquet(FUSED_TEST, index=False)
    logger.info("Wrote %s, %s, %s, %s, %s, %s and %s", RESULTS_CSV.name, WEIGHTS_CSV.name, SPLIT_CSV.name, BANDS_CSV.name, FIGURE.name, model_path.name, FUSED_TEST.name)
    shown = table[(table["eval_rows"] == ALL_ROWS) & (table["threshold_rule"] == "val_best_f1")]
    print(selection.round(4).to_string(index=False))
    print(shown[["method", "role", "precision", "recall", "f1", "roc_auc", "pr_auc", "val_pr_auc"]].round(4).to_string(index=False))
    print(primary.weights().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
