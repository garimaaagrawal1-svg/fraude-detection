"""Heterogeneous transaction graph (PyTorch Geometric ``HeteroData``) for Sparkov.

Schema
------
Node types: ``card`` (cc_num), ``merchant``, ``location`` (1 x 1 degree lat/long grid cell) and
``category``. Edge types, each with a reverse ``rev_<relation>``:

- ``card -[pays]-> merchant``: one edge per transaction, in chronological order. ``edge_attr`` holds
  ``[log_amt, hour, time_idx]`` (``time_idx`` = days since the first training transaction). Each edge
  also has ``time`` (seconds since that moment) and ``split`` (0 train, 1 validation, 2 test).
- ``card -[lives_in]-> location``: the cell of the card's home coordinates.
- ``merchant -[located_at]-> location``: the cell holding most of the merchant's transactions.
- ``merchant -[in]-> category``: one edge per (merchant, category) pair seen.

Static edges have no features; their ``time`` is when the pair first appears.

Train graph and full graph
--------------------------
- ``graph_train`` has only training-period transactions and only the entities and static edges seen
  in training.
- ``graph_full`` adds the validation and test transactions (validation lies between train and test,
  so "full" means every period), the cards that first appear after training, and their static edges.
- Node ids are shared: train entities come first, so every train node has the same id in both graphs.
- Node features of the full graph are the train graph's features: aggregates (transaction counts,
  amounts, merchant counts, night share) are computed over training transactions only, and are zero
  for a card that never appears in training (its count is then 0). The only values taken from the
  first sighting of a card outside training are its static attributes (date of birth, gender, city
  population, home cell), which do not change over time. Age is measured at the end of training.
- Merchants and categories all appear in training in Sparkov, so their features and edges are identical
  in both graphs. The merchant's cell is its most common training-period cell.

Not in the graph
----------------
No fraud labels: not in node features, edge features or any other attribute, and nothing here reads
``is_fraud``. Edge ``i`` of ``pays`` is transaction ``i`` of train, validation and test concatenated
in time order (the order of ``data/processed/features_*.parquet``); a checksum of the transaction ids
in that order is saved with the id mappings so the alignment can be verified.

Known limits
------------
- The static aggregates cover the whole training period, so for a training transaction they include
  that card's later training transactions (no labels, but not strictly "past only"). Message passing
  that respects time can use the ``time`` attribute of the edges.
- Sparkov gives every transaction its own merchant coordinates (about half a degree around the
  customer), so a merchant has no fixed place; ``located_at`` is a weak, one-edge-per-merchant summary.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import HeteroData

from src.features.temporal import NIGHT_END_HOUR, NIGHT_START_HOUR
from src.graph.ids import (
    GRID_DEGREES,
    NODE_TYPES,
    NodeMappings,
    cell_center,
    cell_indices,
    cell_keys,
    ordered_ids,
)

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
SECONDS_PER_DAY = 86_400
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY

INPUT_COLUMNS: tuple[str, ...] = (
    "cc_num", "trans_time", "trans_num", "merchant", "category", "amt", "log_amt", "hour",
    "lat", "long", "merch_lat", "merch_long", "city_pop", "dob", "is_male",
)
NODE_FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    "card": ("age_years", "is_male", "log_city_pop", "log_train_txn_count", "train_amt_mean",
             "train_amt_std", "log_train_n_merchants", "train_night_share"),
    "merchant": ("log_train_txn_count", "train_amt_mean"),
    "location": ("lat_center", "lon_center"),
}
PAYS_EDGE_FEATURES: tuple[str, ...] = ("log_amt", "hour", "time_idx")
BASE_EDGE_TYPES: tuple[tuple[str, str, str], ...] = (
    ("card", "pays", "merchant"),
    ("card", "lives_in", "location"),
    ("merchant", "located_at", "location"),
    ("merchant", "in", "category"),
)


def edge_type_name(edge_type: tuple[str, str, str]) -> str:
    """Text name of an edge type, for example ``card__pays__merchant``."""
    return "__".join(edge_type)


# ---------------------------------------------------------------------------- input

@dataclass(frozen=True)
class Prepared:
    """All transactions in one time-ordered table, with the time origin and period boundaries."""

    tx: pd.DataFrame
    t0: pd.Timestamp
    train_end: pd.Timestamp
    period_end_seconds: dict[str, int]


def prepare_transactions(frames: dict[str, pd.DataFrame]) -> Prepared:
    """Concatenate the train, validation and test frames into one chronological table.

    Args:
        frames: frames keyed ``train``, ``val`` and ``test`` with the columns in ``INPUT_COLUMNS``
            (the label is neither needed nor read), each sorted by time.

    Raises:
        KeyError: if a column is missing.
        ValueError: if a split is empty, or the periods are not strictly consecutive and sorted.
    """
    parts = []
    for code, split in enumerate(SPLITS):
        df = frames[split]
        missing = [c for c in INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise KeyError(f"{split} frame is missing columns {missing}")
        if df.empty:
            raise ValueError(f"{split} frame is empty")
        parts.append(df[list(INPUT_COLUMNS)].assign(split=np.int8(code)))
    tx = pd.concat(parts, ignore_index=True)
    bounds = tx.groupby("split")["trans_time"].agg(["min", "max"])
    if (bounds["min"].to_numpy()[1:] <= bounds["max"].to_numpy()[:-1]).any() or not tx["trans_time"].is_monotonic_increasing:
        raise ValueError("each split must be sorted by time, and train < validation < test must not overlap")

    t0 = tx["trans_time"].iloc[0]
    tx["t"] = ((tx["trans_time"] - t0) // pd.Timedelta(seconds=1)).astype("int64")
    for col in ("cc_num", "merchant", "category"):
        tx[col] = tx[col].astype(str)
    tx["is_night"] = ((tx["hour"] >= NIGHT_START_HOUR) | (tx["hour"] < NIGHT_END_HOUR)).astype("float64")
    tx["home_r"], tx["home_c"] = cell_indices(tx["lat"], tx["long"])
    tx["mer_r"], tx["mer_c"] = cell_indices(tx["merch_lat"], tx["merch_long"])
    ends = {s: int(tx.loc[tx["split"] == i, "t"].max()) for i, s in enumerate(SPLITS)}
    return Prepared(tx=tx, t0=t0, train_end=bounds["max"].iloc[0], period_end_seconds=ends)


# ---------------------------------------------------------------------------- static relations

@dataclass(frozen=True)
class Relations:
    """Static relations. ``t`` is the time (seconds) the relation first appears; ``in_train`` says
    whether it is already present in the training period."""

    card_home: pd.DataFrame          # cc_num, cell, t, in_train
    merchant_cell: pd.DataFrame      # merchant, cell, share, t, in_train
    merchant_category: pd.DataFrame  # merchant, category, t, in_train


def _modal_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """Each merchant's most common cell in ``rows`` (ties: lowest row, then column) and its share."""
    counts = rows.groupby(["merchant", "mer_r", "mer_c"], sort=False).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("merchant")["n"].transform("sum")
    counts = counts.sort_values(["merchant", "n", "mer_r", "mer_c"], ascending=[True, False, True, True])
    return counts.drop_duplicates("merchant")


def build_relations(tx: pd.DataFrame) -> Relations:
    """Derive the static relations. No labels are used.

    A merchant's cell comes from its training-period transactions; a merchant with none (it first
    appears after training) uses all its transactions instead.
    """
    train_rows = tx[tx["split"] == 0]
    train_end_t = int(train_rows["t"].max())

    first_card = tx.drop_duplicates("cc_num")  # tx is time-sorted: the earliest row of each card
    card_home = pd.DataFrame({
        "cc_num": first_card["cc_num"].to_numpy(), "cell": cell_keys(first_card["home_r"], first_card["home_c"]),
        "t": first_card["t"].to_numpy(), "in_train": (first_card["split"] == 0).to_numpy()})

    seen = _modal_cells(train_rows)
    later = _modal_cells(tx[~tx["merchant"].isin(seen["merchant"])])
    modal = pd.concat([seen, later], ignore_index=True)
    first_seen = tx.groupby("merchant")["t"].min()
    merchant_cell = pd.DataFrame({
        "merchant": modal["merchant"].to_numpy(), "cell": cell_keys(modal["mer_r"], modal["mer_c"]),
        "share": modal["share"].to_numpy(), "t": modal["merchant"].map(first_seen).to_numpy(),
        "in_train": np.r_[np.ones(len(seen), dtype=bool), np.zeros(len(later), dtype=bool)]})

    pairs = tx.groupby(["merchant", "category"], sort=False)["t"].min().reset_index()
    pairs["in_train"] = pairs["t"] <= train_end_t
    return Relations(card_home=card_home, merchant_cell=merchant_cell, merchant_category=pairs)


def build_mappings(tx: pd.DataFrame, rel: Relations) -> NodeMappings:
    """Node ids: training-period entities first, then the entities that first appear later."""
    train_rows = tx[tx["split"] == 0]
    home, mcell = rel.card_home, rel.merchant_cell
    ids, n_train = {}, {}
    ids["card"], n_train["card"] = ordered_ids(home.loc[home["in_train"], "cc_num"], home["cc_num"])
    ids["merchant"], n_train["merchant"] = ordered_ids(train_rows["merchant"], tx["merchant"])
    ids["category"], n_train["category"] = ordered_ids(train_rows["category"], tx["category"])
    train_cells = set(home.loc[home["in_train"], "cell"]) | set(mcell.loc[mcell["in_train"], "cell"])
    ids["location"], n_train["location"] = ordered_ids(train_cells, set(home["cell"]) | set(mcell["cell"]))
    return NodeMappings(ids=ids, n_train=n_train, grid_degrees=GRID_DEGREES)


# ---------------------------------------------------------------------------- node features

def node_features(prep: Prepared, rel: Relations, mappings: NodeMappings) -> dict[str, np.ndarray]:
    """Node feature matrices for every node of the full graph (the train graph takes a prefix).

    Aggregates come from training transactions only. Unseen entities get zeros for aggregates.
    """
    tx = prep.tx
    train = tx[tx["split"] == 0]

    first = tx.drop_duplicates("cc_num").set_index("cc_num").reindex(mappings.ids["card"])
    by_card = train.groupby("cc_num")
    agg = pd.DataFrame({
        "n": by_card.size(), "mean": by_card["amt"].mean(), "std": by_card["amt"].std(ddof=0),
        "n_merchants": by_card["merchant"].nunique(), "night": by_card["is_night"].mean(),
    }).reindex(mappings.ids["card"]).fillna(0.0)
    age = (prep.train_end - first["dob"]).dt.total_seconds() / SECONDS_PER_YEAR
    card = np.column_stack([age, first["is_male"], np.log1p(first["city_pop"]), np.log1p(agg["n"]),
                            agg["mean"], agg["std"], np.log1p(agg["n_merchants"]), agg["night"]])

    by_merchant = train.groupby("merchant")
    magg = pd.DataFrame({"n": by_merchant.size(), "mean": by_merchant["amt"].mean()}
                        ).reindex(mappings.ids["merchant"]).fillna(0.0)
    merchant = np.column_stack([np.log1p(magg["n"]), magg["mean"]])

    centres = [cell_center(k, mappings.grid_degrees) for k in mappings.ids["location"]]
    location = np.array(centres, dtype="float64").reshape(-1, 2)
    return {"card": card.astype("float32"), "merchant": merchant.astype("float32"),
            "location": location.astype("float32")}


# ---------------------------------------------------------------------------- assembly

def _add_relation(data: HeteroData, src_type: str, relation: str, dst_type: str, src: np.ndarray,
                  dst: np.ndarray, time: np.ndarray, attr: np.ndarray | None = None,
                  split: np.ndarray | None = None) -> None:
    """Add ``src_type -[relation]-> dst_type`` and the reverse ``dst_type -[rev_<relation>]-> src_type``.

    Both directions carry independent copies of ``time`` and, when given, ``edge_attr`` and ``split``.
    """
    forward = torch.from_numpy(np.stack([src, dst]).astype("int64"))
    for key, edge_index in (((src_type, relation, dst_type), forward),
                            ((dst_type, f"rev_{relation}", src_type), forward.flip(0))):
        store = data[key]
        store.edge_index = edge_index.contiguous()
        store.time = torch.from_numpy(time.astype("int64")).clone()
        if attr is not None:
            store.edge_attr = torch.from_numpy(attr).clone()
        if split is not None:
            store.split = torch.from_numpy(split.astype("int8")).clone()


def _static(frame: pd.DataFrame, src_col: str, dst_col: str, mappings: NodeMappings, src_type: str,
            dst_type: str, train_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(src ids, dst ids, time) of a static relation for the train or the full graph, sorted by id."""
    f = frame[frame["in_train"]] if train_only else frame
    src, dst = mappings.lookup(src_type, f[src_col]), mappings.lookup(dst_type, f[dst_col])
    order = np.lexsort((dst, src))
    return src[order], dst[order], f["t"].to_numpy()[order]


def assemble(name: str, prep: Prepared, rel: Relations, mappings: NodeMappings,
             feats: dict[str, np.ndarray], train_only: bool) -> HeteroData:
    """Build the train graph (``train_only=True``) or the full graph."""
    rows = prep.tx[prep.tx["split"] == 0] if train_only else prep.tx
    n = {t: mappings.size(t, train_only) for t in NODE_TYPES}
    data = HeteroData()
    data.graph_name = name
    for node_type, x in feats.items():
        data[node_type].x = torch.from_numpy(x[: n[node_type]].copy())
    for node_type in NODE_TYPES:
        data[node_type].num_nodes = n[node_type]

    attr = np.column_stack([rows["log_amt"], rows["hour"], rows["t"] / SECONDS_PER_DAY]).astype("float32")
    _add_relation(data, "card", "pays", "merchant", mappings.lookup("card", rows["cc_num"]),
                  mappings.lookup("merchant", rows["merchant"]), rows["t"].to_numpy(), attr, rows["split"].to_numpy())
    _add_relation(data, "card", "lives_in", "location",
                  *_static(rel.card_home, "cc_num", "cell", mappings, "card", "location", train_only))
    _add_relation(data, "merchant", "located_at", "location",
                  *_static(rel.merchant_cell, "merchant", "cell", mappings, "merchant", "location", train_only))
    _add_relation(data, "merchant", "in", "category",
                  *_static(rel.merchant_category, "merchant", "category", mappings, "merchant", "category", train_only))
    data.validate()
    return data


@dataclass(frozen=True)
class GraphBundle:
    """Both graphs plus everything needed to describe and verify them."""

    train: HeteroData
    full: HeteroData
    mappings: NodeMappings
    merchant_cell_share: pd.Series
    document: dict


def order_checksum(trans_num: pd.Series) -> str:
    return hashlib.sha256("\n".join(trans_num.astype(str)).encode("utf-8")).hexdigest()


def build_graphs(frames: dict[str, pd.DataFrame]) -> GraphBundle:
    """Build ``graph_train`` and ``graph_full`` from the processed Sparkov train, val and test frames."""
    prep = prepare_transactions(frames)
    rel = build_relations(prep.tx)
    mappings = build_mappings(prep.tx, rel)
    feats = node_features(prep, rel, mappings)
    train = assemble("train", prep, rel, mappings, feats, train_only=True)
    full = assemble("full", prep, rel, mappings, feats, train_only=False)
    tx = prep.tx
    logger.info("Train graph: %d pays edges; full graph: %d pays edges", train["card", "pays", "merchant"].num_edges,
                full["card", "pays", "merchant"].num_edges)
    document = mappings.to_dict()
    for node_type in NODE_TYPES:
        document["node_types"][node_type]["feature_names"] = list(NODE_FEATURE_NAMES.get(node_type, ()))
    document["edge_types"] = {edge_type_name(e): {"reverse": edge_type_name((e[2], f"rev_{e[1]}", e[0]))}
                              for e in BASE_EDGE_TYPES}
    document["edge_types"][edge_type_name(BASE_EDGE_TYPES[0])]["edge_features"] = list(PAYS_EDGE_FEATURES)
    document["time"] = {"t0": str(prep.t0), "unit": "seconds since t0 (the first training transaction)",
                        "period_end_seconds": prep.period_end_seconds}
    document["pays_edge_order"] = {
        "meaning": "edge i of card-pays-merchant is transaction i of train, val and test concatenated in time order",
        "rows": {s: int((tx["split"] == i).sum()) for i, s in enumerate(SPLITS)},
        "trans_num_sha256": {"train": order_checksum(tx.loc[tx["split"] == 0, "trans_num"]),
                             "full": order_checksum(tx["trans_num"])}}
    document["versions"] = {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__}
    return GraphBundle(train=train, full=full, mappings=mappings,
                       merchant_cell_share=rel.merchant_cell["share"].reset_index(drop=True), document=document)
