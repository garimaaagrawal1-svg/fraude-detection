"""Tests for the graph agent: handcrafted graph features, window embedding lookup, the agent, and the real outputs.

The feature tests include a hand-worked example and a slow reference implementation. The lookup tests use a tiny
embedding folder whose values encode (window, node), so any wrong window or node shows up immediately. The last
tests check the files written by ``python -m src.run_graph_agent`` and are skipped until it has been run.
"""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.agents.graph_agent import FLAG_COLUMNS, GraphAgent
from src.features import graph_features as gf
from src.features.graph_features import GRAPH_FEATURES, compute_graph_features
from src.graph import embeddings as emb
from src.graph.embeddings import EmbeddingLookup, export_window_embeddings, is_current, window_file_names
from src.graph.io import save_graph
from src.graph.temporal import PAYS, PreparedGraph, Standardizer
from src.graph.train_gnn import TrainConfig, TrainResult, load_checkpoint, save_checkpoint
from src.graph.gnn import FraudGNN, parameter_count
from src.graph.build_graph import build_graphs
from tests.test_graph import make_frames
from tests.test_gnn import _scramble_edges

T0 = pd.Timestamp("2019-01-01")


def tx_frame(rows):
    """rows: (card, merchant, seconds after T0)."""
    return pd.DataFrame({"cc_num": [r[0] for r in rows], "merchant": [r[1] for r in rows],
                         "trans_time": [T0 + pd.Timedelta(seconds=r[2]) for r in rows]})


# ---------------------------------------------------------------------------- handcrafted graph features

def test_hand_worked_example(monkeypatch):
    monkeypatch.setattr(gf, "MIN_LABELLED", 1)
    tx = tx_frame([("A", "m1", 0), ("A", "m2", 10), ("B", "m1", 20), ("A", "m1", 30), ("B", "m2", 40), ("A", "m1", 50)])
    is_train = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    fraud = np.array([0, 1, 1, 0, 1, 1])  # the last two labels (validation and test rows) must be ignored
    out = compute_graph_features(tx, is_train, fraud)
    assert out["card_degree"].tolist() == [0, 1, 0, 2, 1, 2]
    assert out["merchant_degree"].tolist() == [0, 0, 1, 2, 1, 2]
    share = out["merchant_fraud_share"].to_numpy()
    assert np.isnan(share[:2]).all()
    assert share[2:].tolist() == pytest.approx([0.0, 0.5, 1.0, 1 / 3])  # fraud among the merchant's EARLIER training rows


def test_rows_at_the_same_second_do_not_count_for_each_other(monkeypatch):
    monkeypatch.setattr(gf, "MIN_LABELLED", 1)
    tx = tx_frame([("A", "m1", 5), ("A", "m2", 5), ("B", "m1", 5), ("A", "m1", 9)])
    out = compute_graph_features(tx, np.ones(4, bool), np.array([1, 1, 1, 0]))
    assert out["card_degree"].tolist() == [0, 0, 0, 2]
    assert out["merchant_degree"].tolist() == [0, 0, 0, 2]
    assert np.isnan(out["merchant_fraud_share"].to_numpy()[:3]).all() and out["merchant_fraud_share"].iloc[3] == 1.0


def test_share_needs_enough_labelled_history_by_default():
    tx = tx_frame([("A", "m1", i) for i in range(30)])
    out = compute_graph_features(tx, np.ones(30, bool), np.ones(30))
    share = out["merchant_fraud_share"].to_numpy()
    assert gf.MIN_LABELLED == 20 and np.isnan(share[: gf.MIN_LABELLED]).all() and (share[gf.MIN_LABELLED:] == 1.0).all()


def random_tx(n=600, seed=1):
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.integers(0, 40 * 86_400, n))
    tx = tx_frame(list(zip(rng.choice([f"c{i}" for i in range(12)], n), rng.choice([f"m{i}" for i in range(7)], n), secs)))
    is_train = (secs < 25 * 86_400)
    return tx, is_train, (rng.random(n) < 0.1).astype(int)


def slow_reference(tx, is_train, fraud, i):
    t = tx["trans_time"].iloc[i]
    before = tx["trans_time"] < t
    same_card, same_merchant = tx["cc_num"] == tx["cc_num"].iloc[i], tx["merchant"] == tx["merchant"].iloc[i]
    labelled = before & same_merchant & pd.Series(is_train, index=tx.index)
    n = int(labelled.sum())
    share = fraud[labelled.to_numpy()].mean() if n >= gf.MIN_LABELLED else np.nan
    return (tx.loc[before & same_card, "merchant"].nunique(), tx.loc[before & same_merchant, "cc_num"].nunique(), share)


def test_matches_a_slow_reference_on_random_data():
    tx, is_train, fraud = random_tx()
    out = compute_graph_features(tx, is_train, fraud)
    ref = np.array([slow_reference(tx, is_train, fraud, i) for i in range(len(tx))], dtype=float)
    assert np.array_equal(out["card_degree"], ref[:, 0]) and np.array_equal(out["merchant_degree"], ref[:, 1])
    assert np.allclose(out["merchant_fraud_share"].to_numpy(), ref[:, 2], equal_nan=True)
    assert out["merchant_fraud_share"].notna().sum() > 100  # the comparison is not vacuous


def test_features_use_no_validation_or_test_labels_and_no_later_rows():
    tx, is_train, fraud = random_tx()
    base = compute_graph_features(tx, is_train, fraud)
    flipped = np.where(is_train, fraud, 1 - fraud)  # change every non-training label
    pd.testing.assert_frame_equal(compute_graph_features(tx, is_train, flipped), base)
    assert not compute_graph_features(tx, is_train, np.where(is_train, 1 - fraud, fraud)).equals(base)  # training labels do matter
    # dropping or reshuffling later rows never changes earlier rows
    cut = tx["trans_time"].quantile(0.5)
    early = tx["trans_time"] < cut
    part = compute_graph_features(tx[early].reset_index(drop=True), is_train[early.to_numpy()], fraud[early.to_numpy()])
    pd.testing.assert_frame_equal(part, base[early.to_numpy()].reset_index(drop=True))
    order = np.random.default_rng(3).permutation(len(tx))
    shuffled = compute_graph_features(tx.iloc[order].reset_index(drop=True), is_train[order], fraud[order])
    pd.testing.assert_frame_equal(shuffled, base.iloc[order].reset_index(drop=True))


def test_a_rows_own_label_is_not_in_its_share():
    tx = tx_frame([("A", "m1", i) for i in range(40)])
    a = compute_graph_features(tx, np.ones(40, bool), np.zeros(40))
    y = np.zeros(40)
    y[30] = 1  # one fraud at row 30
    b = compute_graph_features(tx, np.ones(40, bool), y)
    assert b["merchant_fraud_share"].iloc[30] == a["merchant_fraud_share"].iloc[30] == 0.0  # not in its own feature
    assert b["merchant_fraud_share"].iloc[31] == pytest.approx(1 / 31)


# ---------------------------------------------------------------------------- window embedding lookup

N_WINDOWS, N_CARD, N_MERCHANT, DIM = 4, 5, 3, 4
WINDOW_IDS = [0, 1, 2, 4]  # window 3 has no transactions: a gap


def write_embedding_dir(path):
    """Folder whose values encode (window, node): card = 1000w + 10n + d + 1, merchant = -(same)."""
    path.mkdir(parents=True, exist_ok=True)
    w, n, d = np.meshgrid(np.arange(N_WINDOWS), np.arange(N_CARD), np.arange(DIM), indexing="ij")
    card = (1000 * w + 10 * n + d + 1).astype("float32")
    w, n, d = np.meshgrid(np.arange(N_WINDOWS), np.arange(N_MERCHANT), np.arange(DIM), indexing="ij")
    merchant = -(1000 * w + 10 * n + d + 1).astype("float32")
    card_name, merchant_name, info_name = window_file_names("sage")
    np.save(path / card_name, card)
    np.save(path / merchant_name, merchant)
    (path / "id_maps.json").write_text(json.dumps({"card": [f"c{i}" for i in range(N_CARD)], "merchant": [f"m{i}" for i in range(N_MERCHANT)]}), encoding="utf-8")
    (path / info_name).write_text(json.dumps({"window_days": 7, "window_ids": WINDOW_IDS, "t0": str(T0), "dim": DIM, "ids": "id_maps.json",
                                              "n_train": {"card": 4, "merchant": 3}}), encoding="utf-8")
    return path


@pytest.fixture
def lookup(tmp_path):
    return EmbeddingLookup(write_embedding_dir(tmp_path))


def day(d, h=3):
    return T0 + pd.Timedelta(days=d, hours=h)


def test_lookup_returns_the_vector_of_the_right_window_and_node(lookup):
    times = pd.Series([day(0), day(8), day(15), day(30)])
    card, merchant, cu, mu = lookup.lookup(pd.Series(["c0", "c1", "c3", "c2"]), pd.Series(["m0", "m2", "m1", "m0"]), times)
    expected_window = [0, 1, 2, 3]  # day 30 is in window id 4, which is index 3 of the table
    for i, (c, m) in enumerate([(0, 0), (1, 2), (3, 1), (2, 0)]):
        w = expected_window[i]
        assert card[i].tolist() == [1000 * w + 10 * c + d + 1 for d in range(DIM)]
        assert merchant[i].tolist() == [-(1000 * w + 10 * m + d + 1) for d in range(DIM)]
    assert not cu.any() and not mu.any() and card.dtype == np.float32


def test_lookup_never_uses_a_later_window(lookup):
    # day 22 lies in window id 3 (no table row): the latest earlier window is id 2 (index 2), not id 4
    idx = lookup.window_index(pd.Series([day(22), day(27, 23), day(28), day(3), day(-5), day(400)]))
    assert idx.tolist() == [2, 2, 3, 0, 0, 3]  # before the first window: the first; after the last: the last
    boundary = T0 + pd.Timedelta(days=7)  # exactly at a window start belongs to that window
    assert lookup.window_index(pd.Series([boundary - pd.Timedelta(seconds=1), boundary])).tolist() == [0, 1]


def test_unknown_ids_give_a_zero_vector_and_a_flag(lookup):
    card, merchant, cu, mu = lookup.lookup(pd.Series(["c4", "c0", "nobody"]), pd.Series(["m0", "ghost", "m1"]), pd.Series([day(8)] * 3))
    assert cu.tolist() == [True, False, True]  # c4 is in the id maps but not in the train graph (index 4 >= n_known 4); "nobody" is unmapped
    assert mu.tolist() == [False, True, False]
    assert not card[[0, 2]].any() and not merchant[1].any()
    assert card[1].any() and merchant[0].any() and merchant[2].any()


# ---------------------------------------------------------------------------- the agent

def agent_frame(n, seed, start_day):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype("int8")
    times = T0 + pd.to_timedelta(np.sort(rng.integers(start_day * 86_400, (start_day + 10) * 86_400, n)), unit="s")
    df = pd.DataFrame({"f1": rng.normal(size=n) + 2 * y, "f2": rng.normal(size=n), "cc_num": rng.choice(["c0", "c1", "c2", "c3", "c4"], n),
                       "merchant": rng.choice(["m0", "m1", "m2"], n), "trans_time": times, "is_fraud": y})
    for name in GRAPH_FEATURES:
        df[name] = rng.normal(size=n)
    return df


@pytest.fixture
def agent_data(tmp_path):
    folder = write_embedding_dir(tmp_path / "emb")
    return folder, agent_frame(500, 1, 0), agent_frame(200, 2, 10), agent_frame(200, 3, 20)


def test_input_columns_follow_the_switches(agent_data):
    folder = agent_data[0]
    tabular = GraphAgent(["f1", "f2"], name="a", use_graph_features=False, use_embeddings=False, embedding_dir=folder / "missing")
    graph = GraphAgent(["f1", "f2"], name="c", use_embeddings=False, embedding_dir=folder / "missing")
    full = GraphAgent(["f1", "f2"], embedding_dir=folder)
    assert tabular.matrix_columns == ("f1", "f2") and graph.matrix_columns == ("f1", "f2", *GRAPH_FEATURES)
    assert len(full.matrix_columns) == 2 + 3 + 2 * DIM + 2 and full.matrix_columns[-2:] == FLAG_COLUMNS
    assert set(full.feature_groups().values()) == {"tabular", "graph_features", "embedding", "unseen_flag"}
    assert list(full.feature_groups())[:5] == ["f1", "f2", *GRAPH_FEATURES]


def test_agent_scores_are_probabilities_and_it_learns(agent_data):
    from sklearn.metrics import roc_auc_score
    folder, train, val, test = agent_data
    agent = GraphAgent(["f1", "f2"], embedding_dir=folder).fit(train, val)
    s = agent.score(test)
    assert s.shape == (len(test),) and np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
    assert roc_auc_score(test["is_fraud"], agent.raw_score(test)) > 0.8


def test_embedding_columns_are_wired_to_the_lookup(agent_data):
    folder, train, _, _ = agent_data
    agent = GraphAgent(["f1", "f2"], embedding_dir=folder)
    m = agent._matrix(train.head(6))
    card, merchant, cu, mu = agent.lookup.lookup(train.head(6)["cc_num"], train.head(6)["merchant"], train.head(6)["trans_time"])
    assert m.dtype == np.float32 and m.shape == (6, len(agent.matrix_columns))
    assert np.array_equal(m[:, 5:5 + DIM], card) and np.array_equal(m[:, 5 + DIM:5 + 2 * DIM], merchant)
    assert np.array_equal(m[:, -2], cu.astype("float32")) and np.array_equal(m[:, -1], mu.astype("float32"))


def test_saved_agent_keeps_the_folder_name_not_the_arrays(agent_data, tmp_path):
    folder, train, val, test = agent_data
    agent = GraphAgent(["f1", "f2"], embedding_dir=folder).fit(train, val)
    agent.score(test)  # loads the lookup
    assert agent._lookup is not None
    assert len(pickle.dumps(agent)) < 500_000 and "_lookup" in agent.__getstate__() and agent.__getstate__()["_lookup"] is None
    loaded = GraphAgent.load(agent.save(tmp_path / "graph.joblib"))
    assert loaded._lookup is None
    np.testing.assert_array_equal(loaded.score(test), agent.score(test))


def test_embedding_folder_is_stored_relative_to_the_project(agent_data):
    from src.agents.graph_agent import DEFAULT_EMBEDDING_DIR, stored_dir
    assert stored_dir(DEFAULT_EMBEDDING_DIR) == "models/embeddings"
    assert GraphAgent(["f1"]).embedding_dir == "models/embeddings"
    outside = agent_data[0]  # a temporary folder outside the project keeps its full path
    assert stored_dir(outside) == str(outside) and GraphAgent(["f1"], embedding_dir=outside).embedding_dir == str(outside)


def test_tabular_only_agent_needs_no_embeddings(agent_data):
    _, train, val, test = agent_data
    agent = GraphAgent(["f1", "f2"], name="a", use_graph_features=False, use_embeddings=False, embedding_dir="/no/such/folder").fit(train, val)
    assert np.isfinite(agent.score(test)).all()


# ---------------------------------------------------------------------------- exporting window embeddings

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("export")
    bundle = build_graphs(make_frames())
    names = {t: bundle.document["node_types"][t]["feature_names"] for t in ("card", "merchant", "location")}
    std = Standardizer.fit(bundle.train, names, "all")
    pg = PreparedGraph(bundle.full, np.zeros(bundle.full[PAYS].num_edges), std, torch.device("cpu"))
    torch.manual_seed(config.SEED)
    model = FraudGNN(bundle.full.metadata(), std.in_dims(), pg.num_nodes, hidden=16)
    ckpt = save_checkpoint(folder / "gnn_sage.pt", model, TrainConfig(hidden=16), std, bundle.full.metadata(), std.in_dims(),
                           pg.num_nodes, TrainResult(1, 0.5, 1, 1.0, 9.0, parameter_count(model)))
    graph = save_graph(bundle.full, folder / "full.pt")
    return bundle, std, model, pg, ckpt, graph, folder


def test_window_embeddings_equal_the_snapshot_embeddings_and_ignore_the_future(trained, tmp_path):
    bundle, std, model, pg, ckpt, graph, _ = trained
    files = export_window_embeddings(ckpt, bundle.document, tmp_path, graph)
    cards, merchants = np.load(files[0]), np.load(files[1])
    info = json.loads(files[2].read_text(encoding="utf-8"))
    width = info["window_days"] * 86_400
    assert cards.shape == (len(info["window_ids"]), pg.num_nodes["card"], 16) and merchants.shape[1] == pg.num_nodes["merchant"]
    loaded, _ = load_checkpoint(ckpt)
    loaded.eval()
    k = len(info["window_ids"]) // 2
    direct = loaded.encode(pg.x, pg.snapshot(info["window_ids"][k] * width), pg.num_nodes)
    np.testing.assert_allclose(cards[k], direct["card"].detach().numpy(), atol=1e-6)
    # scrambling every edge from window k onward leaves the embeddings of windows 0..k unchanged
    cut = info["window_ids"][k] * width
    scrambled = save_graph(_scramble_edges(bundle.full, lambda t: t >= cut), tmp_path / "scrambled.pt")
    other = export_window_embeddings(ckpt, bundle.document, tmp_path / "other", scrambled)
    other_cards = np.load(other[0])
    np.testing.assert_array_equal(other_cards[: k + 1], cards[: k + 1])
    assert not np.array_equal(other_cards[k + 1:], cards[k + 1:])


def test_current_check_follows_the_checkpoint_and_variants_get_a_suffix(trained, tmp_path):
    bundle, _, _, _, ckpt, graph, folder = trained
    assert not is_current(tmp_path, ckpt)
    export_window_embeddings(ckpt, bundle.document, tmp_path, graph)
    assert is_current(tmp_path, ckpt)
    other = folder / "other_checkpoint.pt"
    other.write_bytes(ckpt.read_bytes() + b"x")
    assert not is_current(tmp_path, other)
    assert window_file_names("gat")[0] == "card_emb_by_window_gat.npy" and window_file_names("sage")[0] == "card_emb_by_window.npy"
    assert emb.file_sha256(ckpt) == emb.file_sha256(ckpt)


# ---------------------------------------------------------------------------- real outputs

TABLE = config.TABLES_DIR / "p2_graph_agent.csv"
needs_outputs = pytest.mark.skipif(not TABLE.exists(), reason="run python -m src.run_graph_agent first")


@needs_outputs
def test_real_comparison_table_has_every_variant_and_split():
    t = pd.read_csv(TABLE)
    assert sorted(t["variant"].unique()) == ["a", "b", "c", "d"]
    assert len(t) == 4 * 2 * 2 and t["pr_auc"].between(0, 1).all()
    assert set(t["eval_rows"]) == {"all test rows", "test rows, card has >= 100 earlier transactions"}
    assert t[t["variant"] == "b"]["pr_auc_calibrated"].isna().all() and t[t["variant"] != "b"]["pr_auc_calibrated"].notna().all()
    n = t[t["eval_rows"] == "all test rows"].groupby("variant")["n_inputs"].first()
    assert n["a"] == 21 + 17 and n["c"] == n["a"] + 3 and n["d"] == n["c"] + 2 * 64 + 2


DIAGNOSTICS = config.TABLES_DIR / "p2_graph_agent_diagnostics.csv"
CHECKPOINT = config.MODELS_DIR / "gnn" / "gnn_sage.pt"
needs_diagnostics = pytest.mark.skipif(not (TABLE.exists() and DIAGNOSTICS.exists()), reason="run python -m src.run_graph_agent first")


@needs_diagnostics
def test_real_phase1_pipeline_is_reproduced_and_numeric_noise_is_small():
    d = pd.read_csv(DIAGNOSTICS)
    noise = d[d["check"] == "xgboost_numeric_noise"]
    p1 = pd.read_csv(config.TABLES_DIR / "p1_features.csv")
    ref = p1[(p1["feature_set"] == "basic+engineered") & (p1["eval_rows"] == "all test rows") & (p1["threshold_rule"] == "val_best_f1")].iloc[0]
    phase1 = noise[noise["setting"].str.contains("Phase 1") & (noise["split"] == "test")]["pr_auc"].iloc[0]
    assert phase1 == pytest.approx(ref["pr_auc"], abs=1e-6)  # the same pipeline gives the same number
    for split in ("validation", "test"):
        values = noise[noise["split"] == split]["pr_auc"]
        assert values.max() - values.min() < 0.01  # equivalent setups differ only by numeric noise
    gnn = d[d["check"] == "gnn_by_split"].set_index("split")["pr_auc"]
    assert set(gnn.index) == {"train (in-sample)", "validation", "test"}


@needs_outputs
def test_real_lookup_equals_direct_snapshot_encoding_of_the_same_transactions():
    from src.graph.embeddings import EmbeddingLookup
    from src.graph.io import GRAPH_FULL_PATH, load_graph
    model, ckpt = load_checkpoint(CHECKPOINT)
    model.eval()
    pg = PreparedGraph(load_graph(GRAPH_FULL_PATH), np.zeros(1852394), Standardizer.from_dict(ckpt["standardizer"]), torch.device("cpu"))
    splits = ("train", "val", "test")
    tx = pd.concat([pd.read_parquet(config.PROCESSED_DIR / f"features_{s}.parquet", columns=["cc_num", "trans_time"]) for s in splits], ignore_index=True)
    merchants = pd.concat([pd.read_parquet(config.PROCESSED_DIR / f"graph_features_{s}.parquet", columns=["merchant"]) for s in splits], ignore_index=True)["merchant"]
    rows = np.sort(np.random.default_rng(config.SEED).choice(len(tx), 400, replace=False))
    sample = tx.iloc[rows]
    lookup = EmbeddingLookup(config.MODELS_DIR / "embeddings")
    card, merchant, card_unseen, merchant_unseen = lookup.lookup(sample["cc_num"], merchants.iloc[rows], sample["trans_time"])
    width = lookup.width
    src, dst = pg.src[rows].numpy(), pg.dst[rows].numpy()
    known = src < lookup.n_known["card"]
    assert (card_unseen == ~known).all() and known.sum() > 300
    for cut in np.unique((pg.time[rows] // width) * width):
        pick = (pg.time[rows] // width) * width == cut
        emb = model.encode(pg.x, pg.snapshot(int(cut)), pg.num_nodes)
        for idx in np.flatnonzero(pick & known):
            np.testing.assert_allclose(card[idx], emb["card"][src[idx]].detach().numpy(), atol=1e-5)
            np.testing.assert_allclose(merchant[idx], emb["merchant"][dst[idx]].detach().numpy(), atol=1e-5)
    assert not card[~known].any()


@needs_outputs
def test_real_gnn_row_matches_the_gnn_training_table():
    gnn = pd.read_csv(config.TABLES_DIR / "p2_gnn.csv")
    row = gnn[(gnn["run"] == "full") & (gnn["model"] == "sage") & (gnn["node_features"] == "all") & (gnn["eval_split"] == "test")].iloc[0]
    t = pd.read_csv(TABLE)
    mine = t[(t["variant"] == "b") & (t["eval_rows"] == "all test rows")].iloc[0]
    assert mine["pr_auc"] == pytest.approx(row["pr_auc"], abs=2e-3)


@needs_outputs
@pytest.mark.parametrize("split", ["val", "test"])
def test_real_score_files_carry_graph_risk(split):
    from src.run_agents import agent_scores_path
    s = pd.read_parquet(agent_scores_path(split))
    feats = pd.read_parquet(config.PROCESSED_DIR / f"features_{split}.parquet", columns=["trans_num", "is_fraud"])
    assert list(s.columns) == ["trans_num", "behaviour_risk", "temporal_risk", "graph_risk", "is_fraud"]
    assert (s["trans_num"].to_numpy() == feats["trans_num"].to_numpy()).all() and (s["is_fraud"].to_numpy() == feats["is_fraud"].to_numpy()).all()
    assert np.isfinite(s["graph_risk"]).all() and s["graph_risk"].between(0, 1).all()


@needs_outputs
def test_real_importance_shares_and_figure():
    imp = pd.read_csv(config.TABLES_DIR / "p2_graph_agent_importance.csv")
    for variant, g in imp.groupby("variant"):
        assert g["gain_share"].sum() == pytest.approx(1.0) and g["total_gain_share"].sum() == pytest.approx(1.0)
    assert set(imp[imp["variant"] == "d"]["group"]) == {"tabular", "graph_features", "embedding", "unseen_flag"}
    assert (config.FIGURES_DIR / "p2_graph_agent_pr_curves.png").exists() and (config.MODELS_DIR / "agents" / "graph.joblib").exists()
