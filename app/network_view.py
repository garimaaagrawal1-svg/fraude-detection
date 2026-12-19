"""Card-merchant subgraph for the Fraud Network page: pure pandas selection plus the pyvis drawing."""

from __future__ import annotations

import pandas as pd

import sentinel_ui as ui


def edge_table(sample: pd.DataFrame) -> pd.DataFrame:
    """One row per (card, merchant) pair: transactions, fraud transactions, amount. An edge is a fraud edge if any of its transactions is fraud."""
    g = sample.groupby(["cc_num", "merchant"], sort=False)
    edges = g.agg(transactions=("amt", "size"), fraud=("is_fraud", "sum"), amount=("amt", "sum")).reset_index()
    edges["is_fraud_edge"] = edges["fraud"] > 0
    return edges


def two_hop(edges: pd.DataFrame, card: str, max_merchants: int = 25) -> tuple[pd.DataFrame, dict]:
    """2-hop card-merchant subgraph of ``card``: its merchants (fraud merchants first, then busiest, at most ``max_merchants``),
    then every other card with an edge to one of them. Returns the edges and the counts of linked fraud."""
    own = edges[edges["cc_num"] == card].sort_values(["fraud", "transactions"], ascending=False)
    merchants = own["merchant"].head(max_merchants)
    own = own[own["merchant"].isin(merchants)]
    others = edges[edges["merchant"].isin(merchants) & (edges["cc_num"] != card)]
    sub = pd.concat([own, others], ignore_index=True)
    fraud_merchants = set(own.loc[own["is_fraud_edge"], "merchant"])
    linked = others[others["merchant"].isin(fraud_merchants) & others["is_fraud_edge"]]
    counts = {
        "merchants": int(len(merchants)), "other_cards": int(others["cc_num"].nunique()),
        "card_fraud_tx": int(own["fraud"].sum()), "card_fraud_merchants": int(len(fraud_merchants)),
        "linked_fraud_cards": int(linked["cc_num"].nunique()), "linked_fraud_tx": int(linked["fraud"].sum()),
    }
    return sub, counts


def short(card: str) -> str:
    """Card label for display: the last four digits of the (synthetic) number."""
    return f"card ...{str(card)[-4:]}"


def draw(sub: pd.DataFrame, card: str, height: int = 620) -> str:
    """HTML of the pyvis network: fraud edges red, genuine grey, the selected card large and blue (script inlined, no CDN)."""
    from pyvis.network import Network
    net = Network(height=f"{height}px", width="100%", bgcolor=ui.SURFACE, font_color=ui.TEXT, cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=120)
    fraud_merchants = set(sub.loc[sub["is_fraud_edge"], "merchant"])
    for c in sub["cc_num"].unique():
        selected = c == card
        net.add_node(f"c:{c}", label=short(c), shape="dot", size=34 if selected else 16,
                     color={"background": ui.BLUE if selected else ui.BUILT_FILL, "border": ui.BLUE},
                     borderWidth=4 if selected else 1, title=f"{short(c)}" + (" (selected)" if selected else ""),
                     font={"size": 18 if selected else 12})
    for m in sub["merchant"].unique():
        bad = m in fraud_merchants
        net.add_node(f"m:{m}", label=m, shape="square", size=11, color=ui.RED if bad else ui.PLANNED_LINE,
                     title=f"{m}: " + ("has fraud edges" if bad else "no fraud seen"), font={"size": 10})
    for r in sub.itertuples():
        net.add_edge(f"c:{r.cc_num}", f"m:{r.merchant}", color=ui.RED if r.is_fraud_edge else ui.EDGE_GREY,
                     width=2.5 if r.is_fraud_edge else 1,
                     title=f"{r.transactions} transactions, {r.fraud} fraud, total ${r.amount:,.2f}")
    return net.generate_html()
