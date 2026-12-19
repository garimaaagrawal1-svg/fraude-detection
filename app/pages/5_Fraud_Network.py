"""Fraud network page: the 2-hop card-merchant neighbourhood of one card, drawn with pyvis."""

import streamlit as st
import streamlit.components.v1 as components

import network_view as nv
import sentinel_ui as ui

ui.header("Fraud network", "Which merchants a card used, and which other cards used the same merchants.")
sample = ui.require_demo_sample()
edges = nv.edge_table(sample)

c1, c2 = st.columns([2, 1])
fraud_by_card = sample.groupby("cc_num")["is_fraud"].sum()
card = c1.selectbox("Card", list(fraud_by_card.index),
                    format_func=lambda c: f"{nv.short(c)} · {int(fraud_by_card[c])} fraud transactions")
limit = c2.slider("Merchants shown", 5, 60, 25, help="Merchants with fraud come first, then the busiest ones.")

sub, counts = nv.two_hop(edges, card, limit)
a, b, c, d = st.columns(4)
a.metric("Fraud transactions of this card", counts["card_fraud_tx"])
b.metric("Merchants with fraud (this card)", counts["card_fraud_merchants"])
c.metric("Other cards with fraud at those merchants", counts["linked_fraud_cards"])
d.metric("Their fraud transactions there", counts["linked_fraud_tx"])

components.html(nv.draw(sub, card), height=640, scrolling=False)
st.markdown(f"<span style='color:{ui.RED}'>**Red**</span> edges carry at least one fraud transaction, "
            f"<span style='color:{ui.TEXT_MUTED}'>**grey**</span> edges are genuine only. "
            f"The selected card is the large blue circle; squares are merchants (red if they have a fraud edge). "
            f"Showing {counts['merchants']} merchants and {counts['other_cards']} other cards.", unsafe_allow_html=True)
st.caption("Built from the 200 demo transactions and the 10 cards' history in the demo sample, not the full graph the GNN was trained on, "
           "so only these 10 cards can be linked to each other. Labels come from the sample.")
ui.footer()
