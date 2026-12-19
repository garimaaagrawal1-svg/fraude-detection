"""Model comparison page: the four models of the main comparison, PR curves, the ablation and the intervals."""

import plotly.graph_objects as go
import streamlit as st

import sentinel_ui as ui

ui.header("Model comparison", "Sparkov test set: one threshold rule for every model (best F1 on the later half of validation).")
comparison = ui.require_table("p2_comparison", "python -m src.run_ablation")
ablation = ui.require_table("p2_ablation", "python -m src.run_ablation")
diffs = ui.load_table("p2_comparison_differences")

interval = st.radio("Confidence interval", ["By card (primary)", "By transaction"], horizontal=True,
                    help="Cards are resampled together because fraud arrives in bursts per card.")
by_card = interval.startswith("By card")
lo_col, hi_col = ("pr_auc_ci_low", "pr_auc_ci_high") if by_card else ("pr_auc_ci_low_rows", "pr_auc_ci_high_rows")

# ---- table ------------------------------------------------------------------------------
main = comparison[comparison["eval_rows"] == ui.ALL_TEST_ROWS].copy()
st.subheader("Comparison table")
table = main.rename(columns={"label": "Model", "pr_auc": "PR-AUC", lo_col: "Low", hi_col: "High", "precision": "Precision",
                             "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "recall_at_80_precision": "Recall at 80% precision"})
st.dataframe(table[["Model", "PR-AUC", "Low", "High", "Precision", "Recall", "F1", "ROC-AUC", "Recall at 80% precision"]],
             hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.4f") for c in
                            ("PR-AUC", "Low", "High", "Precision", "Recall", "F1", "ROC-AUC", "Recall at 80% precision")})
st.caption("Low and High are the 95% bootstrap interval of PR-AUC (1000 resamples of the test set).")

# ---- intervals chart --------------------------------------------------------------------
fig = go.Figure()
for r in main.itertuples():
    fig.add_trace(go.Scatter(
        x=[r.pr_auc], y=[r.label], mode="markers", name=r.label, marker={"size": 12, "color": ui.MODEL_COLORS[r.model]},
        error_x={"type": "data", "symmetric": False, "array": [getattr(r, hi_col) - r.pr_auc], "arrayminus": [r.pr_auc - getattr(r, lo_col)],
                 "color": ui.MODEL_COLORS[r.model]},
        hovertemplate="%{y}: %{x:.4f}<extra></extra>", showlegend=False))
fig.update_layout(title="PR-AUC with 95% interval")
fig.update_xaxes(title="PR-AUC", showgrid=True)
fig.update_yaxes(autorange="reversed")
st.plotly_chart(ui.style_figure(fig, height=300), width="stretch")

if diffs is not None:
    d_lo, d_hi, d_flag = ("ci_low", "ci_high", "interval_excludes_zero") if by_card else (
        "ci_low_rows", "ci_high_rows", "interval_excludes_zero_rows")
    shown = diffs.rename(columns={"comparison": "Comparison", "difference": "PR-AUC difference", d_lo: "Low", d_hi: "High",
                                  d_flag: "Interval excludes zero"})
    st.markdown("**Paired differences** (same resamples for both models)")
    st.dataframe(shown[["Comparison", "PR-AUC difference", "Low", "High", "Interval excludes zero"]], hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ("PR-AUC difference", "Low", "High")})

# ---- PR curves --------------------------------------------------------------------------
st.subheader("Precision-recall curves")
curves = ui.figure_file("p2_comparison_pr_curves.png")
if curves:
    st.image(str(curves), width="stretch")
else:
    st.info("Figure missing: run `python -m src.run_ablation`.")
confusion = ui.figure_file("p2_comparison_confusion.png")
if confusion:
    with st.expander("Confusion matrices at each model's threshold"):
        st.image(str(confusion), width="stretch")

# ---- ablation ---------------------------------------------------------------------------
st.subheader("Ablation: which agents does the fusion need?")
abl = ablation[ablation["eval_rows"] == ui.ALL_TEST_ROWS].sort_values("pr_auc")
fig = go.Figure(go.Bar(
    x=abl["pr_auc"], y=abl["label"], orientation="h", marker_color=[ui.MAGENTA if n == 3 else ui.BLUE for n in abl["n_agents"]],
    error_x={"type": "data", "symmetric": False, "array": abl["pr_auc_ci_high"] - abl["pr_auc"], "arrayminus": abl["pr_auc"] - abl["pr_auc_ci_low"], "color": ui.TEXT_MUTED},
    text=[f"{v:.4f}" for v in abl["pr_auc"]], textposition="inside", hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
fig.update_xaxes(title="PR-AUC", range=[0.0, 1.0])
st.plotly_chart(ui.style_figure(fig, height=380), width="stretch")
st.caption("Each bar is the fusion refitted on that subset of agents (pink: all three). Intervals are by card; "
           "the ablation has no by-transaction interval.")
ui.footer()
