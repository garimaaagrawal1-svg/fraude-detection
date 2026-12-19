"""Time-respecting inputs for the GNN: windows, snapshots, train-only standardisation, card sampling.

Why snapshots. Mini-batch neighbour sampling (``LinkNeighborLoader``) needs the compiled ``pyg-lib`` or
``torch-sparse`` packages, which are not available for this setup. The graph has few nodes (about a thousand
cards and merchants), so a full-graph encoder pass is cheap, and it can be made time-respecting directly:

- ``pays`` edges are cut into windows of ``window_days`` days by their ``time``.
- A transaction in a window is scored from node embeddings computed on the snapshot of edges with
  ``time < window start``. It never sees its own edge or any later edge, in training, validation or test.
- Static edges (lives_in, located_at, in) enter the snapshot once their ``time`` has passed.

The node features of the graphs still carry the look-ahead documented in ``docs/graph_definition.md``
(training-period aggregates). ``node_features="static"`` drops those columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import HeteroData

from src.graph.gnn import edge_inputs

PAYS = ("card", "pays", "merchant")
PREFIX_EDGE_TYPES = (PAYS, ("merchant", "rev_pays", "card"))  # chronological, so a snapshot is a prefix
AGGREGATE_PREFIXES = ("train_", "log_train_")
SECONDS_PER_DAY = 86_400
EPS = 1e-6


# ---------------------------------------------------------------------------- windows

@dataclass(frozen=True)
class Window:
    """Edges ``lo:hi`` of ``card-pays-merchant`` that fall in one time window; ``cut`` is the window start (s)."""

    cut: int
    lo: int
    hi: int


def make_windows(time: np.ndarray, split: np.ndarray, which: int, window_days: int) -> list[Window]:
    """Windows covering the ``pays`` edges of one split (0 train, 1 validation, 2 test), in time order.

    ``time`` must be non-decreasing and the split's edges contiguous, as built by ``run_graph``.
    """
    if window_days < 1:
        raise ValueError("window_days must be at least 1")
    idx = np.flatnonzero(split == which)
    if idx.size == 0:
        return []
    lo0, hi0 = int(idx[0]), int(idx[-1]) + 1
    if hi0 - lo0 != idx.size:
        raise ValueError("edges of a split must be contiguous")
    width = window_days * SECONDS_PER_DAY
    ids = time[lo0:hi0] // width
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    ends = np.r_[starts[1:], hi0 - lo0]
    return [Window(cut=int(ids[s]) * width, lo=lo0 + int(s), hi=lo0 + int(e)) for s, e in zip(starts, ends)]


# ---------------------------------------------------------------------------- standardisation

def selected_columns(names: list[str], mode: str) -> list[int]:
    """Indices of the node feature columns to use: ``all``, or ``static`` (drop training-period aggregates)."""
    if mode == "all":
        return list(range(len(names)))
    if mode == "static":
        return [i for i, n in enumerate(names) if not n.startswith(AGGREGATE_PREFIXES)]
    raise ValueError(f"node_features must be 'all' or 'static', got {mode!r}")


@dataclass
class Standardizer:
    """Statistics fitted on the train graph only, applied to every graph.

    Node features are standardised per column; a column with (almost) no variance is only centred. A node type
    with no selected column gets a constant ``1`` input. Edge ``log_amt`` (and ``time_idx`` if used) is
    standardised with the statistics of the train graph's ``pays`` edges.
    """

    columns: dict[str, list[int]]
    mean: dict[str, torch.Tensor]
    std: dict[str, torch.Tensor]
    log_amt: tuple[float, float]
    time_idx: tuple[float, float]
    use_time: bool

    @classmethod
    def fit(cls, train_graph: HeteroData, feature_names: dict[str, list[str]], mode: str = "all",
            use_time: bool = False) -> "Standardizer":
        """Fit on ``train_graph`` (never on the full graph)."""
        columns, mean, std = {}, {}, {}
        for node_type in train_graph.node_types:
            if "x" not in train_graph[node_type]:
                continue
            cols = selected_columns(feature_names[node_type], mode)
            columns[node_type] = cols
            if cols:
                x = train_graph[node_type].x[:, cols].double()
                s = x.std(dim=0, unbiased=False)
                mean[node_type], std[node_type] = x.mean(dim=0).float(), torch.where(s < EPS, torch.ones_like(s), s).float()
        attr = train_graph[PAYS].edge_attr.double()
        s_amt, s_time = float(attr[:, 0].std(unbiased=False)), float(attr[:, 2].std(unbiased=False))
        return cls(columns, mean, std, (float(attr[:, 0].mean()), s_amt if s_amt > EPS else 1.0),
                   (float(attr[:, 2].mean()), s_time if s_time > EPS else 1.0), use_time)

    def in_dims(self) -> dict[str, int]:
        """Input size per node type (0 = no features, learn an embedding)."""
        return {t: (len(c) if c else 1) for t, c in self.columns.items()}

    def node_inputs(self, graph: HeteroData) -> dict[str, torch.Tensor]:
        """Standardised node features of ``graph`` for the node types that have features."""
        out = {}
        for node_type, cols in self.columns.items():
            x = graph[node_type].x
            out[node_type] = ((x[:, cols] - self.mean[node_type]) / self.std[node_type]) if cols else torch.ones(x.shape[0], 1)
        return out

    def edge_inputs(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """Head inputs for ``pays`` edge attributes (see ``gnn.edge_inputs``)."""
        return edge_inputs(edge_attr, *self.log_amt, use_time=self.use_time, time_mean=self.time_idx[0], time_std=self.time_idx[1])

    def to_dict(self) -> dict:
        """Plain-Python form for a checkpoint."""
        return {"columns": self.columns, "mean": {k: v.tolist() for k, v in self.mean.items()},
                "std": {k: v.tolist() for k, v in self.std.items()}, "log_amt": list(self.log_amt),
                "time_idx": list(self.time_idx), "use_time": self.use_time}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        """Inverse of :meth:`to_dict`."""
        return cls(d["columns"], {k: torch.tensor(v) for k, v in d["mean"].items()},
                   {k: torch.tensor(v) for k, v in d["std"].items()}, tuple(d["log_amt"]), tuple(d["time_idx"]), d["use_time"])


# ---------------------------------------------------------------------------- prepared graph

class PreparedGraph:
    """A graph with standardised inputs on one device, labels, and time snapshots.

    Args:
        graph: ``graph_train`` or ``graph_full`` (labels are not stored in it).
        labels: 0/1 label of every ``pays`` edge, in edge order.
        standardizer: fitted on the train graph.
        device: torch device for all tensors.
    """

    def __init__(self, graph: HeteroData, labels: np.ndarray, standardizer: Standardizer, device: torch.device) -> None:
        pays = graph[PAYS]
        if len(labels) != pays.num_edges:
            raise ValueError(f"{len(labels)} labels for {pays.num_edges} pays edges")
        self.edge_types = list(graph.edge_types)
        self.num_nodes = {t: int(graph[t].num_nodes) for t in graph.node_types}
        self.device = device
        self.x = {t: v.to(device) for t, v in standardizer.node_inputs(graph).items()}
        self.time = pays.time.numpy()
        if (np.diff(self.time) < 0).any():
            raise ValueError("pays edges must be in time order")
        self.split = pays.split.numpy()
        self.src, self.dst = pays.edge_index[0].to(device), pays.edge_index[1].to(device)
        self.edge_feat = standardizer.edge_inputs(pays.edge_attr).to(device)
        self.y = torch.from_numpy(np.asarray(labels, dtype="float32")).to(device)
        self._index = {et: graph[et].edge_index.to(device) for et in self.edge_types}
        self._static_time = {et: graph[et].time.to(device) for et in self.edge_types if et not in PREFIX_EDGE_TYPES}

    def snapshot(self, cut: int) -> dict[tuple[str, str, str], torch.Tensor]:
        """Edge index of every edge type restricted to edges with ``time < cut`` (seconds)."""
        k = int(np.searchsorted(self.time, cut, side="left"))
        out = {}
        for et in self.edge_types:
            if et in PREFIX_EDGE_TYPES:
                out[et] = self._index[et][:, :k]
            else:
                out[et] = self._index[et][:, self._static_time[et] < cut]
        return out

    def end_cut(self) -> int:
        """A cut after every edge: the snapshot with the whole graph."""
        return int(self.time[-1]) + 1


# ---------------------------------------------------------------------------- sampling for --small

def sample_cards(train: HeteroData, full: HeteroData, labels: np.ndarray, fraction: float, seed: int
                 ) -> tuple[HeteroData, HeteroData, np.ndarray, np.ndarray]:
    """Keep a random ``fraction`` of the cards with all their transactions (both graphs, and the labels).

    Cards are sampled over the full graph; the train graph keeps the sampled cards it contains. Kept cards
    keep their relative order, so the train graph stays a prefix of the full graph, and every card keeps its
    whole history. Edge order (time order) is preserved.

    Returns:
        (train subgraph, full subgraph, labels of the full subgraph's ``pays`` edges, ids of the kept
        cards in the full graph, in the order of the subgraph's card nodes).
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    n_full, n_train = full["card"].num_nodes, train["card"].num_nodes
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(n_full, size=max(1, int(round(fraction * n_full))), replace=False))
    sub_full = full.subgraph({"card": torch.from_numpy(keep)})
    sub_train = train.subgraph({"card": torch.from_numpy(keep[keep < n_train])})
    mask = np.isin(full[PAYS].edge_index[0].numpy(), keep)
    if not np.array_equal(sub_full[PAYS].time.numpy(), full[PAYS].time.numpy()[mask]):
        raise RuntimeError("subgraph edges are not in the original order")
    return sub_train, sub_full, np.asarray(labels)[mask], keep
