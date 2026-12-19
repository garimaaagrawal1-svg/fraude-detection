"""Tests for the transaction graph: edge counts, train/full construction, no look-ahead, no labels.

Unit tests use small hand-built frames that include a card that first appears after training and a
merchant that first appears in the test period. The last tests check the files written by
``python -m src.run_graph`` and are skipped until it has been run.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.graph.build_graph import (
    INPUT_COLUMNS,
    NODE_FEATURE_NAMES,
    SPLITS,
    build_graphs,
    prepare_transactions,
)
from src.graph.ids import NodeMappings, cell_center, cell_indices, cell_key
from src.graph.io import GRAPH_FULL_PATH, GRAPH_TRAIN_PATH, MAPPINGS_PATH, load_graph, load_mappings
from src.graph.stats import graph_stats

PAYS = ("card", "pays", "merchant")
REV_PAYS = ("merchant", "rev_pays", "card")
CATEGORY_OF = {"m0": "gas", "m1": "food", "m2": "shop", "m3": "shop", "m4": "food", "mNew": "gas"}


# ---------------------------------------------------------------------------- synthetic data

def _split(rng, start, days, n, cards, merchants, tag, homes):
    secs = np.sort(rng.integers(0, days * 86_400, n))
    times = pd.Timestamp(start) + pd.to_timedelta(secs, unit="s")
    card = rng.choice(cards, n)
    merchant = rng.choice(merchants, n)
    category = [("gas" if (m == "m4" and rng.random() < 0.3) else CATEGORY_OF[m]) for m in merchant]
    amt = np.round(rng.uniform(1, 400, n), 2)
    h = np.array([homes[c] for c in card])
    return pd.DataFrame({
        "cc_num": card, "trans_time": times, "trans_num": [f"{tag}{i:04d}" for i in range(n)],
        "merchant": merchant, "category": category, "amt": amt, "log_amt": np.log1p(amt), "hour": times.hour.to_numpy(),
        "lat": h[:, 0], "long": h[:, 1],
        "merch_lat": h[:, 0] + rng.uniform(-0.5, 0.5, n), "merch_long": h[:, 1] + rng.uniform(-0.5, 0.5, n),
        "city_pop": [int(1000 * (1 + int(c[1:]))) if c != "cNew" else 777 for c in card],
        "dob": [pd.Timestamp(1950 + 5 * (int(c[1:]) if c != "cNew" else 9), 6, 15) for c in card],
        "is_male": [int(c[1:] if c != "cNew" else 1) % 2 for c in card],
    })


def make_frames(seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Train: cards c0-c4, merchants m0-m4. Validation adds card cNew. Test adds merchant mNew."""
    rng = np.random.default_rng(seed)
    homes = {f"c{i}": (30.2 + 1.3 * i, -101.7 + 1.9 * i) for i in range(5)} | {"cNew": (44.4, -71.3)}
    train = _split(rng, "2019-01-01", 60, 400, [f"c{i}" for i in range(5)], [f"m{i}" for i in range(5)], "tr", homes)
    val = _split(rng, "2019-03-10", 15, 120, ["c0", "c1", "c2", "c3", "cNew"], [f"m{i}" for i in range(5)], "va", homes)
    test = _split(rng, "2019-04-01", 20, 150, ["c1", "c2", "c3", "c4", "cNew"], [f"m{i}" for i in range(5)] + ["mNew"], "te", homes)
    return {"train": train, "val": val, "test": test}


@pytest.fixture(scope="module")
def frames():
    return make_frames()


@pytest.fixture(scope="module")
def bundle(frames):
    return build_graphs(frames)


def assert_same_graph(a, b):
    assert sorted(a.node_types) == sorted(b.node_types) and sorted(a.edge_types) == sorted(b.edge_types)
    for node_type in a.node_types:
        assert a[node_type].num_nodes == b[node_type].num_nodes
        if "x" in a[node_type]:
            assert torch.equal(a[node_type].x, b[node_type].x), node_type
    for edge_type in a.edge_types:
        for key in a[edge_type].keys():
            assert torch.equal(a[edge_type][key], b[edge_type][key]), (edge_type, key)


# ---------------------------------------------------------------------------- required: edge counts

def test_card_merchant_edges_equal_transactions_in_each_split(frames, bundle):
    n = {s: len(frames[s]) for s in SPLITS}
    assert bundle.train[PAYS].num_edges == n["train"]
    assert bundle.full[PAYS].num_edges == n["train"] + n["val"] + n["test"]
    for i, s in enumerate(SPLITS):
        assert int((bundle.full[PAYS].split == i).sum()) == n[s]
    assert int((bundle.train[PAYS].split == 0).sum()) == n["train"] and bundle.train[PAYS].split.max() == 0


def test_reverse_edges_mirror_the_forward_edges(bundle):
    for graph in (bundle.train, bundle.full):
        forward, reverse = graph[PAYS], graph[REV_PAYS]
        assert torch.equal(reverse.edge_index, forward.edge_index.flip(0))
        for key in ("edge_attr", "time", "split"):
            assert torch.equal(reverse[key], forward[key])
        for src, rel, dst in [("card", "lives_in", "location"), ("merchant", "located_at", "location"),
                              ("merchant", "in", "category")]:
            assert torch.equal(graph[dst, f"rev_{rel}", src].edge_index, graph[src, rel, dst].edge_index.flip(0))


# ---------------------------------------------------------------------------- schema and order

def test_schema_features_and_chronological_pays_edges(frames, bundle):
    full = bundle.full
    assert sorted(full.node_types) == ["card", "category", "location", "merchant"]
    assert len(full.edge_types) == 8
    assert full["card"].x.shape[1] == len(NODE_FEATURE_NAMES["card"]) == 8
    assert full["merchant"].x.shape[1] == len(NODE_FEATURE_NAMES["merchant"]) == 2
    assert "x" not in full["category"] and full["category"].num_nodes == 3
    attr = full[PAYS].edge_attr
    assert attr.shape == (len(full[PAYS].time), 3) and attr.dtype == torch.float32
    tx = pd.concat([frames[s] for s in SPLITS], ignore_index=True)
    assert torch.allclose(attr[:, 0], torch.tensor(tx["log_amt"].to_numpy(), dtype=torch.float32))
    assert torch.equal(attr[:, 1], torch.tensor(tx["hour"].to_numpy(), dtype=torch.float32))
    seconds = ((tx["trans_time"] - frames["train"]["trans_time"].iloc[0]) // pd.Timedelta(seconds=1)).to_numpy()
    assert torch.equal(full[PAYS].time, torch.tensor(seconds))
    assert torch.allclose(attr[:, 2], torch.tensor(seconds / 86_400, dtype=torch.float32))
    assert (np.diff(full[PAYS].time.numpy()) >= 0).all()


def test_pays_edges_connect_the_right_entities(frames, bundle):
    m = bundle.mappings
    tx = pd.concat([frames[s] for s in SPLITS], ignore_index=True)
    cards = np.array(m.ids["card"])[bundle.full[PAYS].edge_index[0].numpy()]
    merchants = np.array(m.ids["merchant"])[bundle.full[PAYS].edge_index[1].numpy()]
    assert (cards == tx["cc_num"].to_numpy()).all() and (merchants == tx["merchant"].to_numpy()).all()


def test_train_graph_is_a_prefix_of_the_full_graph(bundle):
    m, tr, fu = bundle.mappings, bundle.train, bundle.full
    for node_type in ("card", "merchant", "location", "category"):
        assert tr[node_type].num_nodes == m.n_train[node_type] <= fu[node_type].num_nodes
    n = tr[PAYS].num_edges
    for key in ("edge_index", "edge_attr", "time", "split"):
        part = fu[PAYS][key][:, :n] if key == "edge_index" else fu[PAYS][key][:n]
        assert torch.equal(tr[PAYS][key], part)
    for node_type in ("card", "merchant", "location"):
        assert torch.equal(tr[node_type].x, fu[node_type].x[: tr[node_type].num_nodes])


def test_entities_first_seen_after_training_only_exist_in_the_full_graph(bundle):
    m = bundle.mappings
    assert m.ids["card"][-1] == "cNew" and m.n_train["card"] == 5 and len(m.ids["card"]) == 6
    assert m.ids["merchant"][-1] == "mNew" and m.n_train["merchant"] == 5 and len(m.ids["merchant"]) == 6
    assert bundle.train["card"].num_nodes == 5 and bundle.full["card"].num_nodes == 6
    assert bundle.train["merchant"].num_nodes == 5 and bundle.full["merchant"].num_nodes == 6
    new_card = m.ids["card"].index("cNew")
    assert not (bundle.train[PAYS].edge_index[0] == new_card).any() if new_card < 5 else True
    assert (bundle.full[PAYS].edge_index[0] == new_card).any()
    assert bundle.train[("card", "lives_in", "location")].num_edges == 5
    assert bundle.full[("card", "lives_in", "location")].num_edges == 6


# ---------------------------------------------------------------------------- no look-ahead, no labels

def _perturbed(frames):
    out = {"train": frames["train"].copy()}
    for s in ("val", "test"):
        d = frames[s].copy()
        d["amt"] = d["amt"] * 1000
        d["log_amt"] = np.log1p(d["amt"])
        d["hour"] = (d["hour"] + 3) % 24
        d["dob"] = d["dob"] + pd.DateOffset(years=5)
        d["lat"] += 1.0
        d["merch_lat"] += 2.0
        d["merchant"] = d["merchant"].where(d["merchant"] != "m0", "m1")
        out[s] = d
    return out


def test_train_graph_ignores_validation_and_test_rows(frames, bundle):
    other = build_graphs(_perturbed(frames))
    assert_same_graph(bundle.train, other.train)
    assert not torch.equal(bundle.full[PAYS].edge_attr, other.full[PAYS].edge_attr)  # the change did happen


def test_node_features_stay_from_training_in_the_full_graph(frames, bundle):
    other = build_graphs(_perturbed(frames))
    for node_type in ("card", "merchant"):
        n = bundle.mappings.n_train[node_type]
        assert torch.equal(bundle.full[node_type].x[:n], other.full[node_type].x[:n]), node_type
    # train-period aggregates of the full graph equal those of the train graph
    assert torch.equal(bundle.full["card"].x[:5, 3:], bundle.train["card"].x[:, 3:])
    # a card first seen after training: aggregates are zero, static attributes come from its first sighting
    new = bundle.full["card"].x[5]
    names = list(NODE_FEATURE_NAMES["card"])
    assert float(new[names.index("log_train_txn_count")]) == 0 and float(new[names.index("train_amt_mean")]) == 0
    assert float(new[names.index("log_city_pop")]) == pytest.approx(np.log1p(777))
    assert float(new[names.index("age_years")]) != float(other.full["card"].x[5][names.index("age_years")])


def test_graph_never_reads_labels(frames, bundle):
    labelled = {s: d.assign(is_fraud=np.arange(len(d)) % 2) for s, d in frames.items()}
    flipped = {s: d.assign(is_fraud=1 - d["is_fraud"]) for s, d in labelled.items()}
    assert_same_graph(build_graphs(labelled).full, build_graphs(flipped).full)
    assert_same_graph(bundle.full, build_graphs(labelled).full)
    assert "is_fraud" not in INPUT_COLUMNS
    for graph in (bundle.train, bundle.full):
        for store in graph.stores:
            for key in store.keys():
                assert key not in ("y", "label", "labels") and "fraud" not in key.lower(), key


def test_static_edge_time_is_when_the_relation_first_appears(frames, bundle):
    tx = pd.concat([frames[s] for s in SPLITS], ignore_index=True)
    t0 = frames["train"]["trans_time"].iloc[0]
    tx["t"] = ((tx["trans_time"] - t0) // pd.Timedelta(seconds=1)).astype("int64")
    m, full = bundle.mappings, bundle.full
    first_card = tx.groupby("cc_num")["t"].min()
    store = full["card", "lives_in", "location"]
    cards = np.array(m.ids["card"])[store.edge_index[0].numpy()]
    assert (store.time.numpy() == first_card.reindex(cards).to_numpy()).all()
    first_pair = tx.groupby(["merchant", "category"])["t"].min()
    store = full["merchant", "in", "category"]
    pairs = list(zip(np.array(m.ids["merchant"])[store.edge_index[0].numpy()],
                     np.array(m.ids["category"])[store.edge_index[1].numpy()]))
    assert (store.time.numpy() == np.array([first_pair[p] for p in pairs])).all()


def test_merchant_with_two_categories_has_two_in_edges(frames, bundle):
    tx = pd.concat(frames.values())
    assert tx[tx["merchant"] == "m4"]["category"].nunique() == 2
    m4 = bundle.mappings.ids["merchant"].index("m4")
    store = bundle.full["merchant", "in", "category"]
    assert int((store.edge_index[0] == m4).sum()) == 2
    assert store.num_edges == tx[["merchant", "category"]].drop_duplicates().shape[0]


def key_of(lat, lon):
    """Cell key of one point."""
    return cell_key(*cell_indices(lat, lon))


def test_merchant_cell_is_the_modal_training_cell_or_later_cell_for_new_merchants(frames):
    f = {s: d.copy() for s, d in frames.items()}
    f["train"].loc[f["train"]["merchant"] == "m0", ["merch_lat", "merch_long"]] = [35.2, -90.2]
    f["train"].loc[f["train"].index[:3], "merchant"] = "m0"
    f["train"].loc[f["train"].index[:3], ["merch_lat", "merch_long"]] = [40.2, -80.2]
    for s in ("val", "test"):
        f[s].loc[f[s]["merchant"] == "m0", ["merch_lat", "merch_long"]] = [45.2, -70.2]
        f[s].loc[f[s]["merchant"] == "mNew", ["merch_lat", "merch_long"]] = [25.2, -100.2]
    b = build_graphs(f)
    m = b.mappings
    keys = np.array(m.ids["location"])

    def cell_of(graph, merchant):
        store = graph["merchant", "located_at", "location"]
        return keys[store.edge_index[1][store.edge_index[0] == m.ids["merchant"].index(merchant)]].item()

    assert cell_of(b.full, "m0") == key_of(35.2, -90.2)  # training majority, not later rows
    assert cell_of(b.train, "m0") == cell_of(b.full, "m0")
    assert cell_of(b.full, "mNew") == key_of(25.2, -100.2)  # only test rows exist
    assert not (b.train["merchant", "located_at", "location"].edge_index[0] == m.ids["merchant"].index("mNew")).any()


def test_hand_computed_node_features():
    t = pd.Timestamp
    base = {"category": "gas", "lat": 36.5, "long": -81.5, "merch_lat": 36.6, "merch_long": -81.4, "city_pop": 100,
            "dob": t("1990-01-01"), "is_male": 1}

    def row(card, time, merchant, amt, num):
        return {**base, "cc_num": card, "trans_time": t(time), "trans_num": num, "merchant": merchant, "amt": amt,
                "log_amt": np.log1p(amt), "hour": t(time).hour}

    train = pd.DataFrame([row("A", "2020-01-01 23:00", "m1", 10.0, "a"), row("B", "2020-01-02 03:00", "m1", 50.0, "c"),
                          row("A", "2020-01-02 12:00", "m2", 30.0, "b")])
    val = pd.DataFrame([row("A", "2020-02-01 12:00", "m1", 999.0, "d")])
    test = pd.DataFrame([row("C", "2020-03-01 12:00", "m1", 999.0, "e")])
    b = build_graphs({"train": train, "val": val, "test": test})
    names = list(NODE_FEATURE_NAMES["card"])
    a = b.full["card"].x[b.mappings.ids["card"].index("A")]
    assert float(a[names.index("log_train_txn_count")]) == pytest.approx(np.log1p(2))
    assert float(a[names.index("train_amt_mean")]) == pytest.approx(20.0)
    assert float(a[names.index("train_amt_std")]) == pytest.approx(10.0)  # population std of 10 and 30
    assert float(a[names.index("log_train_n_merchants")]) == pytest.approx(np.log1p(2))
    assert float(a[names.index("train_night_share")]) == pytest.approx(0.5)  # 23:00 is night, 12:00 is not
    assert float(a[names.index("age_years")]) == pytest.approx((t("2020-01-02 12:00") - t("1990-01-01")).days / 365.25, abs=0.01)
    assert float(a[names.index("is_male")]) == 1 and float(a[names.index("log_city_pop")]) == pytest.approx(np.log1p(100))
    m1 = b.full["merchant"].x[b.mappings.ids["merchant"].index("m1")]
    assert float(m1[0]) == pytest.approx(np.log1p(2)) and float(m1[1]) == pytest.approx(30.0)  # train rows only
    assert b.full["location"].x[0].tolist() == pytest.approx(list(cell_center("36_-82")))


# ---------------------------------------------------------------------------- guards and helpers

def test_prepare_rejects_bad_inputs(frames):
    with pytest.raises(ValueError, match="sorted"):
        prepare_transactions({"train": frames["val"], "val": frames["train"], "test": frames["test"]})
    with pytest.raises(ValueError, match="sorted"):
        prepare_transactions({"train": frames["train"].iloc[::-1], "val": frames["val"], "test": frames["test"]})
    with pytest.raises(KeyError, match="merchant"):
        prepare_transactions({**frames, "val": frames["val"].drop(columns="merchant")})
    with pytest.raises(ValueError, match="empty"):
        prepare_transactions({**frames, "test": frames["test"].iloc[:0]})


def test_cell_helpers():
    rows, cols = cell_indices(np.array([36.99, 0.2, -0.2]), np.array([-81.17, -0.2, 0.2]))
    assert rows.tolist() == [36, 0, -1] and cols.tolist() == [-82, -1, 0]
    assert cell_key(36, -82) == "36_-82" and cell_center("36_-82") == (36.5, -81.5)
    assert cell_center("36_-82", grid=0.5) == (18.25, -40.75)


def test_mappings_lookup_and_json_round_trip(bundle):
    m = bundle.mappings
    again = NodeMappings.from_dict(m.to_dict())
    assert again == m
    assert m.lookup("card", ["c2", "c0"]).tolist() == [m.ids["card"].index("c2"), m.ids["card"].index("c0")]
    with pytest.raises(KeyError, match="no_such_card"):
        m.lookup("card", ["c0", "no_such_card"])
    assert m.size("card", train_only=True) == 5 and m.size("card") == 6


def test_order_checksum_matches_transaction_order(frames, bundle):
    tx = pd.concat([frames[s] for s in SPLITS], ignore_index=True)
    digest = lambda s: hashlib.sha256("\n".join(s).encode("utf-8")).hexdigest()  # noqa: E731
    sha = bundle.document["pays_edge_order"]["trans_num_sha256"]
    assert sha["full"] == digest(tx["trans_num"]) and sha["train"] == digest(frames["train"]["trans_num"])
    assert bundle.document["pays_edge_order"]["rows"] == {s: len(frames[s]) for s in SPLITS}


def test_graph_stats_are_consistent_with_the_graph(bundle):
    for name, graph in (("train", bundle.train), ("full", bundle.full)):
        stats = graph_stats(name, graph, bundle.merchant_cell_share).set_index(["kind", "name"])["value"]
        assert stats[("nodes", "card")] == graph["card"].num_nodes
        assert stats[("edges", "card__pays__merchant")] == graph[PAYS].num_edges
        assert stats[("edges", "merchant__rev_pays__card")] == graph[PAYS].num_edges
        assert stats[("card_degree", "mean")] == pytest.approx(graph[PAYS].num_edges / graph["card"].num_nodes)
        assert stats[("pays_edges_by_split", "train")] == 400
    assert graph_stats("full", bundle.full, bundle.merchant_cell_share).set_index(["kind", "name"])["value"][("pays_edges_by_split", "test")] == 150


# ---------------------------------------------------------------------------- real outputs

_READY = all(p.exists() for p in (GRAPH_TRAIN_PATH, GRAPH_FULL_PATH, MAPPINGS_PATH, config.TABLES_DIR / "p2_graph_stats.csv")) \
    and all((config.PROCESSED_DIR / f"features_{s}.parquet").exists() for s in SPLITS)
needs_outputs = pytest.mark.skipif(not _READY, reason="run python -m src.run_graph first")


@pytest.fixture(scope="module")
def real():
    return load_graph(GRAPH_TRAIN_PATH), load_graph(GRAPH_FULL_PATH), load_mappings()


@needs_outputs
def test_real_card_merchant_edges_equal_split_sizes(real):
    train, full, _ = real
    summary = pd.read_csv(config.TABLES_DIR / "data_summary.csv")
    rows = summary[summary["dataset"] == "sparkov"].set_index("split")["rows"]
    assert train[PAYS].num_edges == rows["train"]
    assert full[PAYS].num_edges == rows.sum()
    for i, s in enumerate(SPLITS):
        assert int((full[PAYS].split == i).sum()) == rows[s]


@needs_outputs
def test_real_edge_order_matches_the_feature_files(real):
    _, _, doc = real
    tx = pd.concat([pd.read_parquet(config.PROCESSED_DIR / f"features_{s}.parquet", columns=["trans_num"]) for s in SPLITS])
    digest = hashlib.sha256("\n".join(tx["trans_num"].astype(str)).encode("utf-8")).hexdigest()
    assert doc["pays_edge_order"]["trans_num_sha256"]["full"] == digest


@needs_outputs
def test_real_mappings_agree_with_the_graphs(real):
    train, full, doc = real
    for node_type, info in doc["node_types"].items():
        assert train[node_type].num_nodes == info["n_train"] and full[node_type].num_nodes == info["n_full"] == len(info["ids"])
        assert len(set(info["ids"])) == len(info["ids"])
    assert list(doc["node_types"]["card"]["ids"][: doc["node_types"]["card"]["n_train"]]) == sorted(doc["node_types"]["card"]["ids"][: doc["node_types"]["card"]["n_train"]])


@needs_outputs
def test_real_train_graph_is_a_prefix_and_has_no_labels_or_nans(real):
    train, full, _ = real
    n = train[PAYS].num_edges
    for key in ("edge_index", "edge_attr", "time", "split"):
        part = full[PAYS][key][:, :n] if key == "edge_index" else full[PAYS][key][:n]
        assert torch.equal(train[PAYS][key], part)
    for node_type in ("card", "merchant", "location"):
        assert torch.equal(train[node_type].x, full[node_type].x[: train[node_type].num_nodes])
        assert torch.isfinite(full[node_type].x).all()
    assert torch.isfinite(full[PAYS].edge_attr).all()
    for graph in (train, full):
        for store in graph.stores:
            assert not any("fraud" in k.lower() or k in ("y", "label") for k in store.keys())
    assert full["card"].num_nodes - train["card"].num_nodes == 31  # cards first seen in validation or test


@needs_outputs
def test_real_stats_table_matches_the_graphs(real):
    train, full, _ = real
    stats = pd.read_csv(config.TABLES_DIR / "p2_graph_stats.csv")
    for name, graph in (("train", train), ("full", full)):
        s = stats[stats["graph"] == name].set_index(["kind", "name"])["value"]
        for node_type in graph.node_types:
            assert s[("nodes", node_type)] == graph[node_type].num_nodes
        for edge_type in graph.edge_types:
            assert s[("edges", "__".join(edge_type))] == graph[edge_type].num_edges
        assert s[("card_degree", "mean")] == pytest.approx(graph[PAYS].num_edges / graph["card"].num_nodes)
