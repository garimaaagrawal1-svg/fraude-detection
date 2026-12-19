"""Independent number check for the Phase 2 documents.

Reuses the extraction and matching rules of ``doc_check`` and supplies the Phase 2 constants, derived values and
count claims. The claims are computed here from the CSV files and the code, not taken from the generator.
"""

from __future__ import annotations

import pandas as pd

from src.config import SEED
from src.features.graph_features import MIN_LABELLED
from src.fusion.risk_bands import DEFAULT_TARGETS
from src.graph.gnn import HIDDEN

TITLE = "Phase 2 number check"
COMMAND = "python -m src.run_docs_phase2"
REVIEW_DATE = "2026-12-19"
N_BOOT = 1000  # src.evaluation.bootstrap.percentile_interval default level and bootstrap size
LEVEL = 95
RECALL_AT_PRECISION = 80  # recall_at_80_precision column


def constants() -> dict[str, tuple[float, str]]:
    """Numbers fixed by the project code or rules rather than by results."""
    return {
        "seed": (SEED, "src.config.SEED"),
        "GNN hidden size": (HIDDEN, "src.graph.gnn.HIDDEN"),
        "embedding values per transaction": (2 * HIDDEN, "card and merchant embedding, 2 x src.graph.gnn.HIDDEN"),
        "minimum labelled merchant history": (MIN_LABELLED, "src.features.graph_features.MIN_LABELLED"),
        "bootstrap resamples": (N_BOOT, "src.evaluation.bootstrap n_boot default"),
        "interval level (%)": (LEVEL, "src.evaluation.bootstrap.percentile_interval level 0.95"),
        "precision level of recall_at_80_precision (%)": (RECALL_AT_PRECISION, "column name recall_at_80_precision"),
        "critical band target (%)": (DEFAULT_TARGETS["critical"] * 100, "src.fusion.risk_bands.DEFAULT_TARGETS"),
        "high band target (%)": (DEFAULT_TARGETS["high"] * 100, "src.fusion.risk_bands.DEFAULT_TARGETS"),
        "medium band target (%)": (DEFAULT_TARGETS["medium"] * 100, "src.fusion.risk_bands.DEFAULT_TARGETS"),
        "phase boundary 25%": (25, "CLAUDE.md: phases P1 to P4"),
        "phase boundary 50%": (50, "CLAUDE.md: phases P1 to P4"),
        "phase boundary 75%": (75, "CLAUDE.md: phases P1 to P4"),
    }


def derived(t: dict[str, pd.DataFrame]) -> dict[str, tuple[float, str]]:
    """Quantities the documents quote that are differences of CSV values, recomputed here."""
    comp = t["p2_comparison"]
    comp = comp[comp["eval_rows"] == "all test rows"].set_index("model")["pr_auc"]
    return {
        "Fusion minus IEEE-style baseline, PR-AUC": (comp["sentinel_fusion"] - comp["ieee_baseline"], "p2_comparison.csv: pr_auc, all test rows"),
        "Fusion minus XGBoost + engineered features, PR-AUC": (comp["sentinel_fusion"] - comp["xgboost_engineered"], "p2_comparison.csv: pr_auc, all test rows"),
    }


def claims(t: dict[str, pd.DataFrame]) -> list[tuple[str, str, str, tuple]]:
    """(document kind, name, regex, expected captures) for counts quoted in sentences."""
    ga = t["p2_graph_agent"]
    n_inputs = int(ga[(ga["variant"] == "d")]["n_inputs"].iloc[0])
    s = t["p2_graph_stats"]

    def count(graph: str, kind: str, name: str) -> str:
        return f"{int(s[(s['graph'] == graph) & (s['kind'] == kind) & (s['name'] == name)]['value'].iloc[0]):,}"

    comp = t["p2_comparison"]
    comp = comp[comp["eval_rows"] == "all test rows"].set_index("model")
    d = t["p2_comparison_differences"].set_index("comparison")
    excl = lambda row: "excludes" if bool(row["interval_excludes_zero"]) else "includes"  # noqa: E731
    return [
        ("review", "graph agent inputs", r"graph agent is a class-weighted XGBoost on (\d+) inputs", (n_inputs,)),
        ("slides", "graph agent inputs (slides)", r"XGBoost on (\d+) inputs", (n_inputs,)),
        ("slides", "train graph size", r"([\d,]+) cards and ([\d,]+) merchants in the train graph",
         (count("train", "nodes", "card"), count("train", "nodes", "merchant"))),
        ("slides", "full graph cards", r"cards first seen later \(([\d,]+) cards in total\)", (count("full", "nodes", "card"),)),
        ("review", "pays edges", r"card-merchant edges equal the transactions of all three splits \(([\d,]+) train, ([\d,]+) validation, ([\d,]+) test\)",
         (count("full", "pays_edges_by_split", "train"),
          count("full", "pays_edges_by_split", "val"), count("full", "pays_edges_by_split", "test"))),
        ("review", "fusion vs XGBoost interval", r"fusion is below plain XGBoost on the engineered features: PR-AUC ([\d.]+) against ([\d.]+).*?which (excludes|includes) zero",
         (f"{comp.loc['sentinel_fusion', 'pr_auc']:.4f}", f"{comp.loc['xgboost_engineered', 'pr_auc']:.4f}", excl(d.loc["sentinel_fusion minus xgboost_engineered"]))),
        ("review", "fusion vs graph agent interval", r"not distinguishable from its own graph agent: difference (-?[\d.]+) .*?which (excludes|includes) zero",
         (f"{d.loc['sentinel_fusion minus graph_agent', 'difference']:.4f}", excl(d.loc["sentinel_fusion minus graph_agent"]))),
        ("review", "fusion vs baseline interval", r"a gain of ([\d.]+) \(95% interval -?[\d.]+ to [\d.]+, which (excludes|includes) zero\)",
         (f"{d.loc['sentinel_fusion minus ieee_baseline', 'difference']:.4f}", excl(d.loc["sentinel_fusion minus ieee_baseline"]))),
    ]
