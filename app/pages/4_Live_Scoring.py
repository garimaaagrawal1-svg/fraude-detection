"""Live scoring page: score one transaction with the full Sentinel pipeline (agents, fusion, risk band)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sentinel_ui as ui
from src.features.basic import SPARKOV_CATEGORIES
from src.inference.history import HISTORY_COLUMNS

ui.header("Live scoring", "Score one transaction with the saved agents, the fusion layer and the risk bands.")
demo = ui.require_demo_sample()
pipeline = ui.get_pipeline()
samples = demo[demo["is_demo"]].sort_values("trans_time")

# ---- choose a transaction ---------------------------------------------------------------
c1, c2 = st.columns([1, 3])
kind = c1.radio("Show", ["Random", "Fraud", "Genuine"], help="Fraud and genuine refer to the label in the test period.")
if kind == "Fraud":
    pool = samples[samples["is_fraud"] == 1]
elif kind == "Genuine":
    pool = samples[samples["is_fraud"] == 0]
else:  # a fixed shuffle (seed 42) so the list does not change between reruns
    pool = samples.iloc[np.random.default_rng(42).permutation(len(samples))]
labels = {r.trans_num: f"{r.trans_time:%Y-%m-%d %H:%M} · card ...{r.cc_num[-4:]} · ${r.amt:,.2f} · {r.category}"
          for r in pool.itertuples()}
chosen = c2.selectbox("Transaction", list(labels), format_func=labels.get)
row = samples[samples["trans_num"] == chosen].iloc[0]

# ---- optional edits ---------------------------------------------------------------------
st.markdown("**Edit the transaction** (optional): the card's history stays the same.")
e1, e2, e3, e4 = st.columns(4)
key = str(chosen)  # new widgets for each sample, so the defaults follow the selection
amount = e1.number_input("Amount ($)", min_value=0.0, value=float(row["amt"]), step=10.0, key=f"amt{key}")
category = e2.selectbox("Category", list(SPARKOV_CATEGORIES), index=list(SPARKOV_CATEGORIES).index(row["category"]), key=f"cat{key}")
hour = e3.slider("Hour of day", 0, 23, int(row["trans_time"].hour), key=f"hour{key}")
distance = e4.number_input("Distance to merchant (km)", min_value=0.0, value=float(row["distance_km"]), step=5.0, key=f"dist{key}")

when = row["trans_time"].replace(hour=hour)
cards_rows = demo[demo["cc_num"] == row["cc_num"]]
history = cards_rows[cards_rows["trans_time"] < row["trans_time"]]  # everything before the chosen transaction
tx = {**row[["cc_num", "merchant", "merch_lat", "merch_long", "city_pop", "age", "is_male"]].to_dict(),
      "trans_num": "live", "trans_time": when, "amt": amount, "category": category, "distance_km": distance}
result = pipeline.score(tx, history[list(HISTORY_COLUMNS)])
edited = (amount, category, hour, distance) != (float(row["amt"]), row["category"], int(row["trans_time"].hour), float(row["distance_km"]))

# ---- result -----------------------------------------------------------------------------
band = result["band"]
left, right = st.columns([1, 1])
with left.container(border=True):
    st.caption("Fused fraud probability")
    st.markdown(f'<div style="font-size:3.6rem;font-weight:700;color:{ui.TEXT};line-height:1.1">'
                f'{result["probability"]:.2%}</div>', unsafe_allow_html=True)
    st.markdown(f'<span style="background:{ui.BAND_COLORS[band]};color:#fff;padding:0.25rem 0.9rem;border-radius:1rem;'
                f'font-weight:600">{band} risk</span>', unsafe_allow_html=True)
    truth = "fraud" if row["is_fraud"] else "genuine"
    st.caption("Recorded label: " + truth + (" (the transaction was edited, so the label may no longer apply)" if edited else ""))
with right.container(border=True):
    st.caption("Agent risks (recalibrated)")
    names = list(result["agent_scores"])
    fig = go.Figure(go.Bar(
        x=[result["agent_scores"][n] for n in names], y=[ui.AGENT_LABELS[n] for n in names], orientation="h",
        marker_color=[ui.AGENT_COLORS[ui.AGENT_LABELS[n]] for n in names],
        text=[f"{result['agent_scores'][n]:.2%}" for n in names], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.3%}<extra></extra>"))
    fig.update_xaxes(range=[0, max(1.0, max(result["agent_scores"].values()) * 1.15)], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(ui.style_figure(fig, height=220), width="stretch")

# ---- history ----------------------------------------------------------------------------
st.subheader("The card's recent history")
recent = history.sort_values("trans_time", ascending=False).head(15)
view = recent.assign(Fraud=recent["is_fraud"].map({0: "", 1: "fraud"}))[
    ["trans_time", "merchant", "category", "amt", "distance_km", "Fraud"]]
st.dataframe(view.rename(columns={"trans_time": "Time", "merchant": "Merchant", "category": "Category", "amt": "Amount ($)",
                                  "distance_km": "Distance (km)"}), hide_index=True, width="stretch",
             column_config={"Amount ($)": st.column_config.NumberColumn(format="%.2f"),
                            "Distance (km)": st.column_config.NumberColumn(format="%.1f")})
st.caption(f"{len(history):,} earlier transactions of this card are used for the card-history features; the 15 latest are shown. "
           "The scores come from `SentinelPipeline` and match the offline scores for unedited transactions.")
ui.footer()
