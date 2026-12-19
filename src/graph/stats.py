"""Summary table of the transaction graphs: nodes and edges per type and card degree."""

from __future__ import annotations

import numpy as np
import pandas as pd
from torch_geometric.data import HeteroData

from src.graph.build_graph import SPLITS, edge_type_name

COLUMNS = ["graph", "kind", "name", "value"]


def graph_stats(name: str, data: HeteroData, merchant_cell_share: pd.Series) -> pd.DataFrame:
    """One row per statistic of one graph, in long form: ``graph, kind, name, value``.

    Kinds: ``nodes`` and ``edges`` (counts per type, reverse edge types included), ``card_degree``
    (mean, median, min and max number of ``pays`` edges per card), ``pays_edges_by_split``, and
    ``merchant_location_share`` (the share of a merchant's transactions that fall in the cell its
    ``located_at`` edge points to: a low value means the edge is a weak summary).
    """
    rows: list[tuple[str, str, float]] = []
    for node_type in data.node_types:
        rows.append(("nodes", node_type, int(data[node_type].num_nodes)))
    for edge_type in data.edge_types:
        rows.append(("edges", edge_type_name(edge_type), int(data[edge_type].num_edges)))

    pays = data["card", "pays", "merchant"]
    degree = np.bincount(pays.edge_index[0].numpy(), minlength=int(data["card"].num_nodes))
    rows += [("card_degree", "mean", float(degree.mean())), ("card_degree", "median", float(np.median(degree))),
             ("card_degree", "min", int(degree.min())), ("card_degree", "max", int(degree.max()))]
    by_split = np.bincount(pays.split.numpy().astype("int64"), minlength=len(SPLITS))
    rows += [("pays_edges_by_split", s, int(by_split[i])) for i, s in enumerate(SPLITS)]
    rows += [("merchant_location_share", "mean", float(merchant_cell_share.mean())),
             ("merchant_location_share", "median", float(merchant_cell_share.median()))]

    out = pd.DataFrame(rows, columns=["kind", "name", "value"])
    out.insert(0, "graph", name)
    out["value"] = pd.Series([v for _, _, v in rows], dtype=object)  # keep counts as integers in the CSV
    return out[COLUMNS]
