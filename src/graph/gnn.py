"""Heterogeneous GNN for fraud classification of ``card -[pays]-> merchant`` transaction edges.

The encoder is a homogeneous two-layer GraphSAGE (or GAT) stack turned into a heterogeneous model with
``torch_geometric.nn.to_hetero``: every edge type gets its own copy of each layer and messages arriving
at a node from different edge types are averaged. Node types are first projected to one hidden size
(a ``Linear`` per type that has features, a learned embedding for a type without, such as ``category``).

The head sees the card embedding, the merchant embedding and the transaction's own edge features:
``[h_card, h_merchant, edge_features] -> MLP -> logit``. The target edge is never part of the graph the
encoder runs on (see ``temporal.snapshot``), so a transaction cannot influence its own embedding.

GAT variant: ``kind="gat"`` swaps ``SAGEConv`` for multi-head ``GATConv`` (heads averaged) and adds a
linear skip connection, because GAT has no self weight and a node with no incoming edge yet would
otherwise lose its own features.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch_geometric.nn import GATConv, SAGEConv, to_hetero

Kind = Literal["sage", "gat"]
HIDDEN = 64
LAYERS = 2
HEADS = 4  # GAT only
DROPOUT = 0.2
# Edge inputs of the head: standardised log amount, then sin and cos of the hour. The absolute time
# index is off by default: it grows without bound, so validation and test would lie outside the range seen in training.
EDGE_FEATURES = ("log_amt_z", "hour_sin", "hour_cos")
TIME_FEATURE = "time_idx_z"


class _Stack(nn.Module):
    """Homogeneous-looking layer stack ``(x, edge_index) -> x`` that ``to_hetero`` makes heterogeneous."""

    def __init__(self, hidden: int, layers: int, kind: Kind, heads: int) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.skips = nn.ModuleList()
        for _ in range(layers):
            if kind == "sage":
                self.convs.append(SAGEConv((hidden, hidden), hidden))
            elif kind == "gat":
                # bipartite edge types need add_self_loops=False; heads are averaged so the size stays `hidden`
                self.convs.append(GATConv((hidden, hidden), hidden, heads=heads, concat=False, add_self_loops=False))
                self.skips.append(nn.Linear(hidden, hidden))
            else:
                raise ValueError(f"kind must be 'sage' or 'gat', got {kind!r}")

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            h = conv(x, edge_index)
            if len(self.skips):
                h = h + self.skips[i](x)
            x = h.relu() if i < len(self.convs) - 1 else h
        return x


class EdgeHead(nn.Module):
    """MLP on ``[source embedding, target embedding, edge features]`` returning one logit per edge."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_src, h_dst, edge_feat], dim=-1)).squeeze(-1)


class FraudGNN(nn.Module):
    """Input projections, heterogeneous encoder and edge classification head.

    Args:
        metadata: ``(node_types, edge_types)`` of the graph (``graph.metadata()``).
        in_dims: input feature size per node type; 0 means "no features, learn an embedding".
        num_nodes: node count per type, used to size the learned embeddings (use the full graph's counts).
        edge_dim: number of edge features given to the head.
    """

    def __init__(self, metadata, in_dims: dict[str, int], num_nodes: dict[str, int], edge_dim: int = len(EDGE_FEATURES),
                 hidden: int = HIDDEN, layers: int = LAYERS, kind: Kind = "sage", heads: int = HEADS,
                 dropout: float = DROPOUT) -> None:
        super().__init__()
        self.hidden = hidden
        self.projections = nn.ModuleDict()
        self.embeddings = nn.ModuleDict()
        for node_type in metadata[0]:
            if in_dims.get(node_type, 0) > 0:
                self.projections[node_type] = nn.Linear(in_dims[node_type], hidden)
            else:
                self.embeddings[node_type] = nn.Embedding(num_nodes[node_type], hidden)
        self.encoder = to_hetero(_Stack(hidden, layers, kind, heads), metadata, aggr="mean")
        self.head = EdgeHead(hidden, edge_dim, dropout)

    def encode(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict, num_nodes: dict[str, int]) -> dict[str, torch.Tensor]:
        """Node embeddings of every type for the graph given by ``edge_index_dict``.

        Args:
            x_dict: standardised features for node types that have them.
            edge_index_dict: the edges the encoder may use (a time snapshot; may be empty for a type).
            num_nodes: nodes per type in this graph (a prefix of the learned embedding table is used).
        """
        h = {}
        for node_type, proj in self.projections.items():
            h[node_type] = proj(x_dict[node_type]).relu()
        for node_type, table in self.embeddings.items():
            h[node_type] = table.weight[: num_nodes[node_type]]
        return self.encoder(h, edge_index_dict)

    def classify(self, emb: dict[str, torch.Tensor], src: torch.Tensor, dst: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        """Logits for the transactions ``card[src] -> merchant[dst]`` with the given edge features."""
        return self.head(emb["card"][src], emb["merchant"][dst], edge_feat)


def edge_inputs(edge_attr: torch.Tensor, log_amt_mean: float, log_amt_std: float, use_time: bool = False,
                time_mean: float = 0.0, time_std: float = 1.0) -> torch.Tensor:
    """Head inputs from raw ``pays`` edge attributes ``[log_amt, hour, time_idx]``.

    ``log_amt`` is standardised with training statistics, the hour becomes ``sin`` and ``cos`` of its angle
    on a 24 hour circle (so 23:00 and 00:00 are neighbours), and ``time_idx`` is added, standardised, only
    when ``use_time`` is set.
    """
    log_amt = (edge_attr[:, 0] - log_amt_mean) / log_amt_std
    angle = edge_attr[:, 1] * (2.0 * math.pi / 24.0)
    columns = [log_amt, torch.sin(angle), torch.cos(angle)]
    if use_time:
        columns.append((edge_attr[:, 2] - time_mean) / time_std)
    return torch.stack(columns, dim=1)


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
