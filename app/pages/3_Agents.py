"""Agents page: what each agent looks at, and how each performs alone on the test set."""

import plotly.express as px
import streamlit as st

import sentinel_ui as ui

ui.header("Agents", "Each agent looks at one aspect of a transaction and returns a calibrated risk between 0 and 1.")

# ---- explanations ---------------------------------------------------------------------
left, right = st.columns(2)
with left.container(border=True):
    st.markdown("#### Behaviour agent")
    st.markdown(
        "**Question:** does this transaction look unlike this card's own habits?\n\n"
        "**Inputs:** how the amount compares with the card's earlier amounts (average, spread, z-score, ratio to "
        "the median), whether the category or merchant is new for the card, the share of the card's spend in this "
        "category, how long the card's history is, the distance to the merchant against the card's usual distance, "
        "and the implied travel speed since the previous transaction. An **Isolation Forest** trained only on "
        "genuine transactions adds an anomaly score as one more input.\n\n"
        "**Model:** class-weighted XGBoost, calibrated with isotonic regression on the validation set."
    )
with right.container(border=True):
    st.markdown("#### Temporal agent")
    st.markdown(
        "**Question:** is the timing and recent activity of this card unusual?\n\n"
        "**Inputs:** transactions by the card in the last hour and last 24 hours, the amount spent in the last "
        "24 hours, seconds since the card's previous transaction, a night flag (22:00 to 05:00) and a burst score "
        "(last-hour count against the card's average hourly rate).\n\n"
        "**Model:** class-weighted XGBoost with the same calibration. A small sequence model over the card's last "
        "10 transactions is planned as an optional second scorer."
    )
st.caption("Both agents use only the card's earlier transactions. Their risks are meant to be combined by the "
           "fusion layer, so each one alone is expected to be weaker than the full model.")

# ---- metrics --------------------------------------------------------------------------
agents = ui.require_table("p1_agents", "python -m src.run_agents")
st.subheader("Each agent alone, Sparkov test set")
c1, c2 = st.columns(2)
evaluated = c1.selectbox("Evaluated on", list(dict.fromkeys(agents["eval_rows"])),
                         format_func=lambda s: "All test rows" if s == ui.ALL_TEST_ROWS else "Cards with 100+ earlier transactions")
rule = c2.selectbox("Threshold", list(ui.RULE_LABELS), format_func=ui.RULE_LABELS.get)
view = agents[(agents["eval_rows"] == evaluated) & (agents["threshold_rule"] == rule)].copy()
view["Agent"] = view["agent"].map(ui.AGENT_LABELS)
shown = view.rename(columns={
    "n_inputs": "Inputs", "threshold": "Threshold", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "pr_auc_uncalibrated": "PR-AUC before calibration",
    "brier": "Brier score", "brier_uncalibrated": "Brier before calibration"})
number = st.column_config.NumberColumn
st.dataframe(
    shown[["Agent", "Inputs", "Threshold", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
           "PR-AUC before calibration", "Brier score", "Brier before calibration"]],
    hide_index=True, width="stretch",
    column_config={
        "Inputs": number(format="%d"),
        "PR-AUC": st.column_config.ProgressColumn("PR-AUC", format="%.4f", min_value=0.0, max_value=1.0),
        **{c: number(format="%.4f") for c in ("Threshold", "Precision", "Recall", "F1", "ROC-AUC",
                                              "PR-AUC before calibration")},
        "Brier score": number(format="%.5f"), "Brier before calibration": number(format="%.5f")})
st.caption("The Brier score measures how well the risk matches the observed fraud rate (lower is better). "
           "Calibration lowers it for both agents and can cost a little PR-AUC.")

# ---- what each agent relies on ---------------------------------------------------------
importance = ui.load_table("p1_agent_importance")
if importance is not None:
    st.subheader("What each agent relies on")
    cols = st.columns(2)
    for col, (name, g) in zip(cols, importance.groupby("agent")):
        top = g.sort_values("gain_share", ascending=False).head(8).sort_values("gain_share")
        label = ui.AGENT_LABELS[name]
        fig = px.bar(top, x="gain_share", y="feature", orientation="h", title=label,
                     color_discrete_sequence=[ui.AGENT_COLORS[label]], labels={"gain_share": "Share of gain", "feature": ""})
        fig.update_xaxes(tickformat=".0%")
        fig.update_traces(hovertemplate="%{y}: %{x:.1%}<extra></extra>")
        col.plotly_chart(ui.style_figure(fig, height=340), width="stretch")
    st.caption("Average gain per split, normalised over each agent's inputs. "
               "`iforest_anomaly` is the Isolation Forest score.")

iforest = ui.load_table("p1_agent_iforest")
corr = ui.load_table("p1_agent_correlation")
if iforest is not None and corr is not None:
    i, c = iforest.iloc[0], corr.iloc[0]
    st.markdown(f"- The Isolation Forest score on its own reaches ROC-AUC **{i['roc_auc']:.3f}** and PR-AUC "
                f"**{i['pr_auc']:.3f}** (a random score would give PR-AUC {i['fraud_rate']:.3f}).\n"
                f"- The two agents' scores are only weakly rank-correlated (Spearman **{c['spearman']:.2f}**), "
                "so they carry different information for the fusion layer.")

files = ui.saved_files("agents")
if files:
    st.caption("Saved agents (`models/agents/`): " + ", ".join(f"{n} ({s / 1024:,.0f} KB)" for n, s in files))

ui.footer()
