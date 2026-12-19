"""Graph agent: build it, compare it with simpler models, and write its scores.

Usage: python -m src.run_graph_agent

Needs the trained GNN (``python -m src.run_gnn``: ``models/gnn/gnn_sage.pt`` and ``models/embeddings/id_maps.json``),
``data/processed/graph_full.pt``, the feature files and the agent score files of ``run_agents``.

Steps: derive the time-window embeddings from the GNN checkpoint, compute the handcrafted graph features, then fit
four comparison models on the training split (thresholds chosen on validation, applied to test):

  a) XGBoost on the tabular features only        c) XGBoost + handcrafted graph features
  b) the GNN alone                               d) XGBoost + GNN embeddings + graph features  (the graph agent)

Writes results/tables/p2_graph_agent.csv, p2_graph_agent_importance.csv, p2_graph_agent_diagnostics.csv,
results/figures/p2_graph_agent_pr_curves.png,
models/agents/graph.joblib and a ``graph_risk`` column (the calibrated score of d) in
data/processed/agent_scores_{val,test}.parquet. Re-running ``run_agents`` rewrites those files without ``graph_risk``.
"""

from __future__ import annotations

import logging
import time

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src import config  # noqa: E402
from src.agents.graph_agent import DEFAULT_EMBEDDING_DIR, GraphAgent  # noqa: E402
from src.evaluation.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from src.evaluation.plots import plot_pr_curves  # noqa: E402
from src.features.build import ALL_FEATURES, features_path  # noqa: E402
from src.features.graph_features import SPLITS, build_graph_features, graph_features_path  # noqa: E402
from src.graph.embeddings import export_window_embeddings, is_current  # noqa: E402
from src.graph.io import GRAPH_FULL_PATH, load_graph, load_mappings  # noqa: E402
from src.graph.labels import get_edge_labels  # noqa: E402
from src.graph.temporal import PreparedGraph, Standardizer, make_windows  # noqa: E402
from src.graph.train_gnn import load_checkpoint, predict  # noqa: E402
from src.models.baselines import Spec, build_pipeline  # noqa: E402
from src.run_agents import agent_path, agent_scores_path  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

RESULTS_CSV = config.TABLES_DIR / "p2_graph_agent.csv"
IMPORTANCE_CSV = config.TABLES_DIR / "p2_graph_agent_importance.csv"
DIAGNOSTICS_CSV = config.TABLES_DIR / "p2_graph_agent_diagnostics.csv"
FIGURE = config.FIGURES_DIR / "p2_graph_agent_pr_curves.png"
CHECKPOINT = config.MODELS_DIR / "gnn" / "gnn_sage.pt"
GNN_RESULTS = config.TABLES_DIR / "p2_gnn.csv"
MATURE_MIN_HISTORY = 100
ALL_ROWS = "all test rows"
MATURE_ROWS = f"test rows, card has >= {MATURE_MIN_HISTORY} earlier transactions"
COLUMNS = ["variant", "model", "description", "n_inputs", "eval_rows", "threshold_rule", "threshold", "precision", "recall", "f1",
           "roc_auc", "pr_auc", "pr_auc_calibrated", "val_pr_auc", "train_s", "tn", "fp", "fn", "tp"]
# (variant letter, model key, description, agent options); b) is the GNN alone and has no agent
VARIANTS = [
    ("a", "xgboost_tabular", "XGBoost, tabular features only", {"use_graph_features": False, "use_embeddings": False}),
    ("c", "xgboost_graph_features", "XGBoost, tabular + handcrafted graph features", {"use_graph_features": True, "use_embeddings": False}),
    ("d", "graph", "Graph agent: XGBoost, tabular + graph features + GNN embeddings", {"use_graph_features": True, "use_embeddings": True}),
]
CURVE_LABELS = {"a": "a) XGBoost, tabular only", "b": "b) GNN alone", "c": "c) + graph features",
                "d": "d) + embeddings (graph agent)"}


def load_frames() -> dict[str, pd.DataFrame]:
    """Feature frames per split: tabular features, ids, label, ``merchant`` and the graph features (rows aligned)."""
    frames = {}
    for split in SPLITS:
        feats = pd.read_parquet(features_path(split))
        graph = pd.read_parquet(graph_features_path(split))
        if not (feats["trans_num"].to_numpy() == graph["trans_num"].to_numpy()).all():
            raise ValueError(f"{split}: feature and graph-feature files are not in the same row order")
        frames[split] = pd.concat([feats, graph.drop(columns="trans_num")], axis=1)
    return frames


def gnn_scores(frames: dict[str, pd.DataFrame], doc: dict) -> dict[str, np.ndarray]:
    """Fraud probabilities of the GNN alone for every row, scored in time order from snapshots.

    Training rows are in-sample for the GNN (it was fitted on them); validation and test rows are not.
    """
    model, ckpt = load_checkpoint(CHECKPOINT)
    std = Standardizer.from_dict(ckpt["standardizer"])
    graph, labels = load_graph(GRAPH_FULL_PATH), get_edge_labels(doc)
    pg = PreparedGraph(graph, labels, std, torch.device("cpu"))
    out = {}
    for i, split in enumerate(SPLITS):
        probs, y = predict(model, pg, make_windows(pg.time, pg.split, i, ckpt["config"]["window_days"]))
        if not np.array_equal(y.astype("int8"), frames[split]["is_fraud"].to_numpy()):
            raise ValueError(f"{split}: GNN edge labels differ from the feature file labels")
        out[split] = probs
    return out


def metric_rows(variant: str, model: str, description: str, n_inputs, train_s: float, y_val: np.ndarray, p_val: np.ndarray,
                test: pd.DataFrame, p_test: np.ndarray, calibrated_test: np.ndarray | None) -> list[dict]:
    """Test metrics on all test rows and on cards with long history; thresholds from validation (all rows)."""
    tuned = best_f1_threshold(y_val, p_val)
    y = test["is_fraud"].to_numpy()
    mature = (test["card_txn_count"] >= MATURE_MIN_HISTORY).to_numpy()
    rows = []
    for label, mask in ((ALL_ROWS, np.ones(len(y), bool)), (MATURE_ROWS, mature)):
        cal = float(average_precision_score(y[mask], calibrated_test[mask])) if calibrated_test is not None else float("nan")
        for rule, thr in (("fixed_0.5", 0.5), ("val_best_f1", tuned)):
            rows.append({"variant": variant, "model": model, "description": description, "n_inputs": n_inputs, "eval_rows": label,
                         "threshold_rule": rule, **compute_metrics(y[mask], p_test[mask], thr), "pr_auc_calibrated": cal,
                         "val_pr_auc": float(average_precision_score(y_val, p_val)), "train_s": round(train_s, 1)})
    return rows


def diagnostic_rows(frames: dict[str, pd.DataFrame], p_a: dict[str, np.ndarray], gnn: dict[str, np.ndarray]) -> list[dict]:
    """Checks that help read the comparison.

    - ``gnn_by_split``: PR-AUC of the GNN alone on training (in-sample), validation and test rows.
    - ``xgboost_numeric_noise``: PR-AUC of the tabular XGBoost under numerically equivalent setups (float32 or float64
      inputs, standardised or not). Trees do not depend on scaling, so differences between these rows are numeric noise
      (histogram bin edges) and set the size below which differences between models should not be read.
    """
    names = {"train": "train (in-sample)", "val": "validation", "test": "test"}
    rows = [{"check": "gnn_by_split", "setting": "GNN alone", "split": names[s], "n_rows": len(frames[s]),
             "pr_auc": float(average_precision_score(frames[s]["is_fraud"], gnn[s]))} for s in SPLITS]
    y_train = frames["train"]["is_fraud"].to_numpy()
    X = {s: frames[s][list(ALL_FEATURES)].to_numpy("float64") for s in SPLITS}
    scale = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    plain = XGBClassifier(tree_method="hist", n_jobs=-1, random_state=config.SEED, eval_metric="aucpr", scale_pos_weight=scale).fit(X["train"], y_train)
    phase1 = build_pipeline(Spec("xgboost", "class_weight"), y_train).fit(X["train"], y_train)
    settings = [("float32, unscaled (variant a)", lambda s: p_a[s]),
                ("float64, unscaled", lambda s: plain.predict_proba(X[s])[:, 1]),
                ("float64, standardised (the Phase 1 pipeline)", lambda s: phase1.predict_proba(X[s])[:, 1])]
    for label, scores in settings:
        for split in ("val", "test"):
            rows.append({"check": "xgboost_numeric_noise", "setting": label, "split": names[split], "n_rows": len(frames[split]),
                         "pr_auc": float(average_precision_score(frames[split]["is_fraud"], scores(split)))})
    return rows


def importance_rows(variant: str, agent: GraphAgent) -> list[dict]:
    """Share of XGBoost gain per input group (tabular, graph features, embeddings, flags)."""
    booster = agent.model.get_booster()
    names = {f"f{i}": c for i, c in enumerate(agent.matrix_columns)}
    gain = {names[k]: v for k, v in booster.get_score(importance_type="gain").items()}
    total = {names[k]: v for k, v in booster.get_score(importance_type="total_gain").items()}
    groups = agent.feature_groups()
    g, t = pd.Series({c: gain.get(c, 0.0) for c in groups}), pd.Series({c: total.get(c, 0.0) for c in groups})
    out = []
    for group in dict.fromkeys(groups.values()):
        cols = [c for c, grp in groups.items() if grp == group]
        out.append({"variant": variant, "group": group, "n_columns": len(cols), "gain_share": float(g[cols].sum() / g.sum()),
                    "total_gain_share": float(t[cols].sum() / t.sum())})
    return out


def add_graph_risk(split: str, risk: np.ndarray, trans_num: pd.Series) -> None:
    """Insert or replace the ``graph_risk`` column (before ``is_fraud``) in the agent score file of ``split``."""
    path = agent_scores_path(split)
    scores = pd.read_parquet(path)
    if not (scores["trans_num"].to_numpy() == trans_num.to_numpy()).all():
        raise ValueError(f"{path.name} is not in the same row order as the feature file")
    scores = scores.drop(columns="graph_risk", errors="ignore")
    scores.insert(scores.columns.get_loc("is_fraud"), "graph_risk", np.asarray(risk, dtype="float64"))
    scores.to_parquet(path, index=False)


def main() -> None:
    """Build the graph agent and the comparison table, figure and score files."""
    setup_logging()
    config.set_seed()
    if not CHECKPOINT.exists():
        raise SystemExit(f"{CHECKPOINT} not found: train the GNN first (python -m src.run_gnn, or the Colab notebook)")
    doc = load_mappings()
    if not is_current(DEFAULT_EMBEDDING_DIR, CHECKPOINT):
        export_window_embeddings(CHECKPOINT, doc, DEFAULT_EMBEDDING_DIR)
    build_graph_features()
    frames = load_frames()
    train, val, test = frames["train"], frames["val"], frames["test"]
    y_val, y_test = val["is_fraud"].to_numpy(), test["is_fraud"].to_numpy()

    rows, curves, importance, scores = [], {}, [], {}
    for variant, key, description, options in VARIANTS:
        agent = GraphAgent(ALL_FEATURES, name=key, **options).fit(train, val)
        p_val, p_test = agent.raw_score(val), agent.raw_score(test)
        cal_val, cal_test = agent.calibrate(p_val), agent.calibrate(p_test)
        rows += metric_rows(variant, key, description, len(agent.matrix_columns), agent.fit_seconds, y_val, p_val, test, p_test, cal_test)
        curves[variant] = p_test
        if variant == "a":
            raw_a = {"val": p_val, "test": p_test}
        if variant != "a":
            importance += importance_rows(variant, agent)
        if variant == "d":
            scores = {"val": cal_val, "test": cal_test}
            agent.save(agent_path("graph"))
        del agent

    t0 = time.perf_counter()
    gnn = gnn_scores(frames, doc)
    pd.DataFrame(diagnostic_rows(frames, raw_a, gnn)).to_csv(DIAGNOSTICS_CSV, index=False)
    rows += metric_rows("b", "gnn_alone", "GNN alone (GraphSAGE edge classifier)", float("nan"), time.perf_counter() - t0, y_val,
                        gnn["val"], test, gnn["test"], None)
    curves["b"] = gnn["test"]
    if GNN_RESULTS.exists():
        saved = pd.read_csv(GNN_RESULTS)
        saved = saved[(saved["model"] == "sage") & (saved["node_features"] == "all") & (saved["eval_split"] == "test") & (saved["run"] == "full")]
        if len(saved):
            logger.info("GNN test PR-AUC: recomputed %.4f, in p2_gnn.csv %.4f", average_precision_score(y_test, gnn["test"]), saved["pr_auc"].iloc[0])

    table = pd.DataFrame(rows)[COLUMNS]
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_CSV, index=False)
    pd.DataFrame(importance).to_csv(IMPORTANCE_CSV, index=False)
    for split, frame in (("val", val), ("test", test)):
        add_graph_risk(split, scores[split], frame["trans_num"])
    fig = plot_pr_curves([(CURVE_LABELS[v], y_test, curves[v]) for v in "abcd"], "Test set: graph agent and its comparison models (PR curves)")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s, %s, %s, %s and graph_risk in agent_scores_{val,test}.parquet", RESULTS_CSV.name, IMPORTANCE_CSV.name,
                DIAGNOSTICS_CSV.name, FIGURE.name)
    shown = table[(table["eval_rows"] == ALL_ROWS) & (table["threshold_rule"] == "val_best_f1")]
    print(shown[["variant", "model", "n_inputs", "precision", "recall", "f1", "roc_auc", "pr_auc", "val_pr_auc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
