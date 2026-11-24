"""Baselines page: filterable results table, PR-AUC chart, and the engineered-features comparison."""

import re

import plotly.express as px
import streamlit as st

import sentinel_ui as ui

ui.header("Baselines", "Six classifiers, four imbalance strategies and a soft-voting ensemble, scored on the test set. "
                       "Thresholds are chosen on the validation set.")

base = ui.require_table("p1_baselines", "python -m src.run_baselines")
MODEL_ORDER = [m for m in ui.MODEL_LABELS if m in set(base["model"])]
STRATEGY_ORDER = [s for s in ui.STRATEGY_LABELS if s in set(base["strategy"])]

# ---- filters --------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
dataset = c1.selectbox("Dataset", sorted(base["dataset"].unique()), format_func=ui.DATASET_LABELS.get)
rule = c2.selectbox("Threshold", list(ui.RULE_LABELS), format_func=ui.RULE_LABELS.get)
in_dataset = base[(base["dataset"] == dataset) & (base["threshold_rule"] == rule)]
models = c3.multiselect("Model", [m for m in MODEL_ORDER if m in set(in_dataset["model"])],
                        default=[m for m in MODEL_ORDER if m in set(in_dataset["model"])],
                        format_func=ui.MODEL_LABELS.get)
strategies = c4.multiselect("Imbalance strategy", STRATEGY_ORDER, default=STRATEGY_ORDER,
                            format_func=ui.STRATEGY_LABELS.get)

view = in_dataset[in_dataset["model"].isin(models) & in_dataset["strategy"].isin(strategies)].copy()
if view.empty:
    st.info("No results match these filters.")
    st.stop()
view["Model"] = view["model"].map(ui.MODEL_LABELS)
view["Strategy"] = view["strategy"].map(ui.STRATEGY_LABELS)

# ---- table ----------------------------------------------------------------------------
st.subheader("Results")
table = view.sort_values("pr_auc", ascending=False).rename(columns={
    "subsampled": "Subsampled", "threshold": "Threshold", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "val_pr_auc": "Validation PR-AUC", "train_s": "Train (s)"})
number = st.column_config.NumberColumn
st.dataframe(
    table[["Model", "Strategy", "Subsampled", "Threshold", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
           "Validation PR-AUC", "Train (s)"]],
    hide_index=True, width="stretch",
    column_config={
        "PR-AUC": st.column_config.ProgressColumn("PR-AUC", format="%.4f", min_value=0.0, max_value=1.0),
        **{c: number(format="%.4f") for c in ("Threshold", "Precision", "Recall", "F1", "ROC-AUC", "Validation PR-AUC")},
        "Train (s)": number(format="%.1f"),
    })
sub_rows = view[view["subsampled"]]["train_rows"]
note = "Sorted by test PR-AUC. PR-AUC does not depend on the threshold; precision, recall and F1 do."
if len(sub_rows):
    note += (f" KNN and SVM were trained on a stratified subsample of {int(sub_rows.max()):,} rows; "
             "the SVM is a linear SVM with calibrated probabilities.")
st.caption(note)

# ---- chart ----------------------------------------------------------------------------
fig = px.bar(view, x="Model", y="pr_auc", color="Strategy", barmode="group",
             color_discrete_map=ui.STRATEGY_COLORS,
             category_orders={"Model": [ui.MODEL_LABELS[m] for m in MODEL_ORDER],
                              "Strategy": [ui.STRATEGY_LABELS[s] for s in STRATEGY_ORDER]},
             labels={"pr_auc": "PR-AUC (test)"}, title=f"PR-AUC by model and strategy, {ui.DATASET_LABELS[dataset]}",
             custom_data=["subsampled"])
fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.4f}<br>subsampled: %{customdata[0]}<extra></extra>")
if len(view) <= 16:
    fig.update_traces(texttemplate="%{y:.3f}", textposition="outside", cliponaxis=False, textfont_size=11)
fig.update_yaxes(range=[0, 1.05], tickformat=".1f")
fig.update_xaxes(title=None)
st.plotly_chart(ui.style_figure(fig), width="stretch")

curves = ui.figure_file(f"p1_pr_curves_{dataset}.png")
if curves is not None:
    with st.expander("Precision-recall curves of the five best models"):
        st.image(str(curves), width=720)

# ---- engineered features --------------------------------------------------------------
st.subheader("Do the engineered card-history features help?")
feats = ui.load_table("p1_features")
if feats is None:
    st.info("Run `python -m src.run_features` to generate the comparison.")
else:
    st.caption("Sparkov only (ULB has no card ids). XGBoost with class weights, same settings both times. "
               "\"Cards with 100+ earlier transactions\" drops cards new to the test period, where early history is thin.")
    f = feats[feats["threshold_rule"] == rule].copy()
    f["Features"] = f["feature_set"].map(ui.FEATURE_SET_LABELS)
    def evaluated_on(label: str) -> str:
        """Short x-axis label for an ``eval_rows`` value from p1_features.csv."""
        if label == ui.ALL_TEST_ROWS:
            return "All test rows"
        minimum = re.search(r">= (\d+)", label).group(1)
        return f"Cards with {minimum}+ earlier transactions"

    f["Evaluated on"] = f["eval_rows"].map(evaluated_on)

    pr = f[f["eval_rows"] == ui.ALL_TEST_ROWS].set_index("feature_set")["pr_auc"]
    if {"basic", "basic+engineered"} <= set(pr.index):
        m1, m2, m3 = st.columns(3)
        m1.metric("PR-AUC, basic features", f"{pr['basic']:.4f}")
        m2.metric("PR-AUC, basic + engineered", f"{pr['basic+engineered']:.4f}", f"{pr['basic+engineered'] - pr['basic']:+.4f}")
        m3.caption(f"All test rows, {ui.RULE_LABELS[rule].lower()} threshold.")

    left, right = st.columns([2, 3])
    left.dataframe(
        f.rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"})
         [["Features", "Evaluated on", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]],
        hide_index=True, width="stretch",
        column_config={c: number(format="%.4f") for c in ("Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")})
    fig2 = px.bar(f, x="Evaluated on", y="pr_auc", color="Features", barmode="group", text_auto=".3f",
                  color_discrete_map=ui.FEATURE_SET_COLORS, labels={"pr_auc": "PR-AUC (test)"},
                  title="PR-AUC with and without engineered features",
                  category_orders={"Features": list(ui.FEATURE_SET_LABELS.values())})
    fig2.update_traces(textposition="outside", cliponaxis=False)
    fig2.update_yaxes(range=[0, 1.05], tickformat=".1f")
    fig2.update_xaxes(title=None)
    right.plotly_chart(ui.style_figure(fig2, height=340), width="stretch")

    importance = ui.figure_file("p1_feature_importance_gain.png")
    if importance is not None:
        with st.expander("Which features does the model use? (gain importance)"):
            st.image(str(importance), width=720)
    unseen = ui.load_table("p1_unseen_cards")
    if unseen is not None:
        with st.expander("Caveat: cards that never appear in the training period"):
            for r in unseen.itertuples():
                st.markdown(f"- **{r.split}**: {r.rows_on_unseen_cards:,} rows on {r.unseen_cards} unseen cards, "
                            f"fraud rate {r.fraud_rate_unseen_cards:.0%} (seen cards: {r.fraud_rate_seen_cards:.2%}).")
            st.caption("This is a quirk of the simulated data, so a model could partly learn \"new card means fraud\". "
                       "The 100+ earlier transactions view above avoids those rows.")

ui.footer()
