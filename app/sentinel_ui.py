"""Shared paths, cached loaders, palette and layout helpers for the Sentinel Streamlit app.

The app never trains and never touches datasets: it reads only ``results/`` and ``models/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

if str(ROOT) not in sys.path:  # the pipeline lives in src/; the app imports it the way the tests do
    sys.path.insert(0, str(ROOT))

FOOTER = "Sentinel · M.Tech AI · GHRU Amravati"

# One palette for the whole app (categorical slots 1-5 of the project palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
RED, EDGE_GREY = "#d62b3b", "#b4b3ae"  # fraud edges and genuine edges in the network view
TEXT, TEXT_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BUILT_FILL, PLANNED_FILL, PLANNED_LINE = "#cde2fb", "#f1f0ec", "#8a8985"

DATASET_LABELS = {"sparkov": "Sparkov", "ulb": "ULB"}
MODEL_LABELS = {
    "logreg": "Logistic regression", "knn": "KNN", "svm": "SVM (linear)", "decision_tree": "Decision tree",
    "random_forest": "Random forest", "xgboost": "XGBoost", "soft_voting": "Soft-voting ensemble",
}
STRATEGY_LABELS = {"none": "None", "smote": "SMOTE", "undersample": "Undersampling", "class_weight": "Class weights"}
STRATEGY_COLORS = {"None": BLUE, "SMOTE": ORANGE, "Undersampling": AQUA, "Class weights": YELLOW}
FEATURE_SET_LABELS = {"basic": "Basic features", "basic+engineered": "Basic + engineered"}
FEATURE_SET_COLORS = {"Basic features": BLUE, "Basic + engineered": ORANGE}
AGENT_LABELS = {"behaviour": "Behaviour agent", "temporal": "Temporal agent", "graph": "Graph agent"}
AGENT_COLORS = {"Behaviour agent": BLUE, "Temporal agent": ORANGE, "Graph agent": AQUA}
BAND_COLORS = {"Low": AQUA, "Medium": YELLOW, "High": ORANGE, "Critical": RED}
MODEL_COLORS = {"ieee_baseline": BLUE, "xgboost_engineered": ORANGE, "graph_agent": AQUA, "sentinel_fusion": MAGENTA}
RULE_LABELS = {"val_best_f1": "Best F1 on validation", "fixed_0.5": "Fixed 0.5"}
ALL_TEST_ROWS = "all test rows"


# ---------------------------------------------------------------------------- loaders

@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame | None:
    """Read ``results/tables/<name>.csv``; None if it has not been generated."""
    path = TABLES / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def require_table(name: str, command: str) -> pd.DataFrame:
    """Like :func:`load_table`, but stop the page with a hint if the file is missing."""
    df = load_table(name)
    if df is None:
        st.error(f"`results/tables/{name}.csv` is missing. Generate it with `{command}`.")
        st.stop()
    return df


@st.cache_data(show_spinner=False)
def load_json(relative_path: str) -> dict | None:
    """Read a JSON file under ``models/`` (e.g. ``baselines/sparkov_best.json``); None if absent."""
    path = MODELS / relative_path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def figure_file(relative_path: str) -> Path | None:
    """Path of a figure under ``results/figures/`` if it exists."""
    path = FIGURES / relative_path
    return path if path.exists() else None


@st.cache_data(show_spinner=False)
def saved_files(folder: str, pattern: str = "*.joblib") -> list[tuple[str, int]]:
    """(file name, size in bytes) of saved artifacts in ``models/<folder>/``."""
    return [(p.name, p.stat().st_size) for p in sorted((MODELS / folder).glob(pattern))]


@st.cache_resource(show_spinner="Loading the Sentinel pipeline...")
def get_pipeline():
    """Load the saved agents, fusion layer, bands, merchant table and embeddings once per server process."""
    from src.inference.pipeline import SentinelPipeline
    return SentinelPipeline.load()


@st.cache_data(show_spinner=False)
def load_demo_sample() -> pd.DataFrame | None:
    """The demo sample (200 test transactions with their card history); None if it has not been built."""
    from src.inference.demo import DEMO_PATH, load_demo
    return load_demo() if DEMO_PATH.exists() else None


def require_demo_sample() -> pd.DataFrame:
    """Demo sample, or stop the page with a hint."""
    demo = load_demo_sample()
    if demo is None:
        st.error("`data/samples/demo_transactions.parquet` is missing. Build it with `python -m src.run_inference`.")
        st.stop()
    return demo


def fusion_headline(comparison: pd.DataFrame) -> list[dict]:
    """Headline rows from ``p2_comparison`` (all test rows): PR-AUC with the by-card interval, in the table's order."""
    rows = comparison[comparison["eval_rows"] == ALL_TEST_ROWS]
    return [{"model": r["model"], "label": r["label"], "pr_auc": float(r["pr_auc"]),
             "low": float(r["pr_auc_ci_low"]), "high": float(r["pr_auc_ci_high"])} for _, r in rows.iterrows()]


# ---------------------------------------------------------------------------- headline numbers

def headline_numbers(baselines: pd.DataFrame, features: pd.DataFrame | None) -> dict:
    """Best Sparkov baseline vs the best current Sparkov model, both chosen by validation PR-AUC.

    Reports the test PR-AUC of each. The current best is the better of the best baseline and the
    best engineered-features row (when ``features`` is available), so it is never below the baseline.
    """
    base = baselines[baselines["dataset"] == "sparkov"].sort_values("val_pr_auc", ascending=False).iloc[0]
    best = {"label": f"{MODEL_LABELS[base['model']]} + {STRATEGY_LABELS[base['strategy']].lower()}",
            "pr_auc": float(base["pr_auc"]), "val_pr_auc": float(base["val_pr_auc"])}
    current = dict(best)
    if features is not None:
        rows = features[(features["eval_rows"] == ALL_TEST_ROWS) & (features["feature_set"] != "basic")]
        if len(rows):
            row = rows.sort_values("val_pr_auc", ascending=False).iloc[0]
            if float(row["val_pr_auc"]) > best["val_pr_auc"]:
                current = {"label": f"{MODEL_LABELS[row['model']]} + {STRATEGY_LABELS[row['strategy']].lower()}, "
                                    f"{FEATURE_SET_LABELS[row['feature_set']].lower()}",
                           "pr_auc": float(row["pr_auc"]), "val_pr_auc": float(row["val_pr_auc"])}
    return {"baseline": best, "current": current, "gain": current["pr_auc"] - best["pr_auc"]}


# ---------------------------------------------------------------------------- layout

def header(title: str, intro: str) -> None:
    """Page title and one-line intro (same on every page)."""
    st.title(title)
    st.caption(intro)


def footer() -> None:
    """Footer shown at the bottom of every page."""
    st.divider()
    st.markdown(f'<div style="text-align:center;color:{TEXT_MUTED};font-size:0.85rem">{FOOTER}</div>',
                unsafe_allow_html=True)


def style_figure(fig, height: int = 420):
    """Apply the shared Plotly look: light surface, muted grid, legend on top, tight margins."""
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"color": TEXT_MUTED, "size": 13}, margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "title": None},
        title={"x": 0, "font": {"size": 16, "color": TEXT}},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, title_font={"size": 13})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font={"size": 13})
    return fig
