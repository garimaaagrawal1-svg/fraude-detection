"""Sentinel Streamlit app: Overview page and navigation.

Run from the project root:  streamlit run app/app.py
The app only reads results/ and models/; it never trains and never reads datasets.
"""

import pandas as pd
import streamlit as st

import sentinel_ui as ui

st.set_page_config(page_title="Sentinel", page_icon=":material/shield:", layout="wide")

ARCHITECTURE = f"""
digraph Sentinel {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.55;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="{ui.BLUE}",
        fillcolor="{ui.BUILT_FILL}", fontcolor="{ui.TEXT}", margin="0.18,0.10"];
  edge [color="{ui.PLANNED_LINE}", arrowsize=0.7];

  tx   [label="Transaction\\nstream"];
  feat [label="Card-history\\nfeatures"];
  beh  [label="Behaviour\\nagent"];
  tmp  [label="Temporal\\nagent"];
  gra  [label="Graph\\nagent"];
  fus  [label="Fusion\\nlayer"];
  dec  [label="Risk score\\nand decision"];
  xai  [label="Explanation", style="rounded,filled,dashed", color="{ui.PLANNED_LINE}", fillcolor="{ui.PLANNED_FILL}"];
  drift [label="Drift monitor and\\nfederated learning", style="rounded,filled,dashed", color="{ui.PLANNED_LINE}", fillcolor="{ui.PLANNED_FILL}"];

  tx -> feat; tx -> gra;
  feat -> beh; feat -> tmp;
  beh -> fus; tmp -> fus; gra -> fus;
  fus -> dec -> xai;
  drift -> fus [style=dashed];
}}
"""


@st.cache_data(show_spinner=False)
def summary_for(dataset: str) -> pd.DataFrame:
    """Dataset summary table (rows, fraud, rate, period) for one dataset, formatted for display."""
    table = ui.require_table("data_summary", "python -m src.run_data")
    d = table[table["dataset"] == dataset].copy()
    if dataset == "ulb":  # ULB has no calendar: Time is seconds since the first transaction
        for col in ("start", "end"):  # the CSV column mixes dates and seconds, so it was read as text
            d[col] = d[col].map(lambda x: f"{float(x):,.0f} s")
    d["fraud_rate"] = d["fraud_rate"] * 100
    return d.rename(columns={"split": "Split", "rows": "Rows", "fraud": "Fraud", "fraud_rate": "Fraud rate (%)",
                             "start": "From", "end": "To"}).drop(columns="dataset")


def overview() -> None:
    """Overview page: what Sentinel is, architecture, headline numbers, datasets."""
    ui.header("Sentinel", "Adaptive multi-agent explainable credit card fraud detection")
    st.markdown(
        "- Specialist **agents** score each card transaction from a different angle: the card's behaviour, "
        "its timing, and the transaction graph.\n"
        "- A **fusion layer** combines the agents' risk scores, adapts to concept drift and keeps data private "
        "with federated learning.\n"
        "- Every decision comes with an **explanation**, so analysts can see why a transaction was flagged."
    )

    st.subheader("Headline: PR-AUC on the Sparkov test set")
    comparison = ui.require_table("p2_comparison", "python -m src.run_ablation")
    rows = {r["model"]: r for r in ui.fusion_headline(comparison)}
    base, xgb, fusion = rows["ieee_baseline"], rows["xgboost_engineered"], rows["sentinel_fusion"]
    a, b, c = st.columns(3)
    a.metric("IEEE-style baseline", f"{base['pr_auc']:.4f}")
    a.caption(base["label"])
    b.metric("XGBoost + engineered features", f"{xgb['pr_auc']:.4f}", f"{xgb['pr_auc'] - base['pr_auc']:+.4f}")
    b.caption("single model, Phase 1 best")
    c.metric("Sentinel fusion", f"{fusion['pr_auc']:.4f}", f"{fusion['pr_auc'] - base['pr_auc']:+.4f}")
    c.caption(f"three agents fused; 95% interval {fusion['low']:.4f} to {fusion['high']:.4f}. Differences are against the baseline.")
    st.caption("PR-AUC (area under the precision-recall curve) is the primary metric because fraud is rare. "
               "The test period is only used to report the result. Sentinel fusion beats the baseline but, on this test set, "
               "not plain XGBoost with engineered features; see Model comparison for the intervals.")

    st.subheader("Architecture")
    st.graphviz_chart(ARCHITECTURE, width="stretch")
    st.caption("Solid blue boxes are built; dashed grey boxes are planned.")

    st.subheader("Datasets")
    left, right = st.columns(2)
    for col, key, blurb in ((left, "sparkov", "Primary. Simulated card transactions with a time-based split "
                                              "(train, validation = last 15% of the training period, test = later)."),
                            (right, "ulb", "Reference. Anonymised European card data, stratified 70/15/15 split, "
                                           "used to reproduce the IEEE baseline.")):
        col.markdown(f"**{ui.DATASET_LABELS[key]}**")
        col.caption(blurb)
        col.dataframe(summary_for(key), hide_index=True, width="stretch", column_config={
            "Rows": st.column_config.NumberColumn(format="%d"), "Fraud": st.column_config.NumberColumn(format="%d"),
            "Fraud rate (%)": st.column_config.NumberColumn(format="%.3f")})
    ui.footer()


pages = [
    st.Page(overview, title="Overview", icon=":material/home:", default=True, url_path="overview"),
    st.Page("pages/1_Data.py", title="Data", icon=":material/bar_chart:", url_path="data"),
    st.Page("pages/2_Baselines.py", title="Baselines", icon=":material/compare_arrows:", url_path="baselines"),
    st.Page("pages/3_Agents.py", title="Agents", icon=":material/smart_toy:", url_path="agents"),
    st.Page("pages/4_Live_Scoring.py", title="Live scoring", icon=":material/speed:", url_path="live-scoring"),
    st.Page("pages/5_Fraud_Network.py", title="Fraud network", icon=":material/hub:", url_path="fraud-network"),
    st.Page("pages/6_Model_Comparison.py", title="Model comparison", icon=":material/leaderboard:", url_path="model-comparison"),
]
st.navigation(pages).run()


