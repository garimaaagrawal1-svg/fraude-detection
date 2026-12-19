"""Tests for the transaction-edge GNN: time-respecting snapshots, standardisation, training, export.

Models are tiny (hidden size 16) and trained on the small synthetic graph from ``tests/test_graph.py``,
which has a card and a merchant that first appear after training. The last tests check the files written by
``python -m src.run_gnn --small`` and are skipped until it has been run.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.graph import train_gnn
from src.graph.build_graph import SPLITS, build_graphs
from src.graph.gnn import EDGE_FEATURES, FraudGNN, edge_inputs, parameter_count
from src.graph.labels import expected_checksum, load_edge_labels, save_edge_labels
from src.graph.temporal import (
    PAYS,
    PREFIX_EDGE_TYPES,
    PreparedGraph,
    Standardizer,
    make_windows,
    sample_cards,
    selected_columns,
)
from src.graph.train_gnn import (
    TrainConfig,
    TrainResult,
    export_embeddings,
    fit,
    load_checkpoint,
    pos_weight_from,
    predict,
    save_checkpoint,
    update_results_csv,
    window_logits,
)
from tests.test_graph import make_frames

CPU = torch.device("cpu")
HIDDEN = 16


# ---------------------------------------------------------------------------- shared setup

@pytest.fixture(scope="module")
def bundle():
    return build_graphs(make_frames())


@pytest.fixture(scope="module")
def names(bundle):
    return {t: bundle.document["node_types"][t]["feature_names"] for t in ("card", "merchant", "location")}


@pytest.fixture(scope="module")
def labels(bundle):
    """Learnable synthetic labels: the largest 10% of amounts (all splits)."""
    log_amt = bundle.full[PAYS].edge_attr[:, 0].numpy()
    return (log_amt > np.quantile(log_amt, 0.9)).astype("int8")


def make_setup(bundle, names, labels, kind="sage", mode="all"):
    std = Standardizer.fit(bundle.train, names, mode)
    n_train = bundle.train[PAYS].num_edges
    train_pg = PreparedGraph(bundle.train, labels[:n_train], std, CPU)
    full_pg = PreparedGraph(bundle.full, labels, std, CPU)
    torch.manual_seed(config.SEED)
    model = FraudGNN(bundle.full.metadata(), std.in_dims(), full_pg.num_nodes, hidden=HIDDEN, kind=kind)
    windows = {s: make_windows(full_pg.time, full_pg.split, i, 7) for i, s in enumerate(SPLITS)}
    windows["train_graph"] = make_windows(train_pg.time, train_pg.split, 0, 7)
    return std, train_pg, full_pg, model, windows


@pytest.fixture(scope="module")
def setup(bundle, names, labels):
    return make_setup(bundle, names, labels)


# ---------------------------------------------------------------------------- windows and snapshots

def test_windows_partition_a_split_exactly():
    day = 86_400
    time = np.array([0, 100, 6 * day, 7 * day, 8 * day, 20 * day, 20 * day + 5, 22 * day])
    split = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    train = make_windows(time, split, 0, 7)
    assert [(w.cut, w.lo, w.hi) for w in train] == [(0, 0, 3), (7 * day, 3, 5)]
    val = make_windows(time, split, 1, 7)
    assert [(w.cut, w.lo, w.hi) for w in val] == [(14 * day, 5, 7), (21 * day, 7, 8)]
    for w in train + val:  # every edge sits at or after its window start and within one window width
        assert (time[w.lo:w.hi] >= w.cut).all() and (time[w.lo:w.hi] < w.cut + 7 * day).all()
    assert make_windows(time, split, 2, 7) == []


def test_windows_reject_bad_input():
    with pytest.raises(ValueError, match="window_days"):
        make_windows(np.array([0, 1]), np.array([0, 0]), 0, 0)
    with pytest.raises(ValueError, match="contiguous"):
        make_windows(np.array([0, 1, 2]), np.array([0, 1, 0]), 0, 7)


def test_windows_of_the_real_layout_cover_every_edge(setup):
    _, _, full_pg, _, windows = setup
    covered = sum(w.hi - w.lo for s in SPLITS for w in windows[s])
    assert covered == len(full_pg.time)
    assert windows["train"][0].lo == 0 and windows["test"][-1].hi == len(full_pg.time)


def test_snapshot_contains_only_edges_strictly_before_the_cut(setup):
    _, _, pg, _, windows = setup
    for w in (windows["train"][0], windows["train"][3], windows["val"][1], windows["test"][-1]):
        snap = pg.snapshot(w.cut)
        k = int((pg.time < w.cut).sum())
        assert snap[PAYS].shape[1] == k and snap[("merchant", "rev_pays", "card")].shape[1] == k
        assert (pg.time[: snap[PAYS].shape[1]] < w.cut).all()
        for et, t in pg._static_time.items():
            assert snap[et].shape[1] == int((t < w.cut).sum())
        assert set(snap) == set(pg.edge_types)
    # an edge with time exactly equal to the cut is not in the snapshot (the window's own edges are excluded)
    w = windows["val"][0]
    assert w.cut <= pg.time[w.lo] and pg.snapshot(int(pg.time[w.lo]))[PAYS].shape[1] == int((pg.time < pg.time[w.lo]).sum())


def _scramble_edges(graph, mask_of, seed=0):
    """Copy of ``graph`` where edges chosen by ``mask_of(time)`` get random endpoints and attributes."""
    g = copy.deepcopy(graph)
    rng = np.random.default_rng(seed)
    for et in g.edge_types:
        store = g[et]
        late = torch.from_numpy(mask_of(store.time.numpy()))
        n = int(late.sum())
        if n == 0:
            continue
        src_t, _, dst_t = et
        store.edge_index[0, late] = torch.from_numpy(rng.integers(0, g[src_t].num_nodes, n))
        store.edge_index[1, late] = torch.from_numpy(rng.integers(0, g[dst_t].num_nodes, n))
        if "edge_attr" in store:
            store.edge_attr[late] = torch.randn(n, store.edge_attr.shape[1])
    return g


def test_embeddings_never_depend_on_edges_at_or_after_the_cut(bundle, names, labels, setup):
    std, _, pg, model, windows = setup
    model.eval()
    w = windows["val"][1]
    emb = model.encode(pg.x, pg.snapshot(w.cut), pg.num_nodes)

    future_scrambled = PreparedGraph(_scramble_edges(bundle.full, lambda t: t >= w.cut), labels, std, CPU)
    emb_future = model.encode(future_scrambled.x, future_scrambled.snapshot(w.cut), future_scrambled.num_nodes)
    for node_type in emb:
        assert torch.equal(emb[node_type], emb_future[node_type]), node_type

    # control: scrambling edges BEFORE the cut must change the embeddings, otherwise the test could not see a leak
    past_scrambled = PreparedGraph(_scramble_edges(bundle.full, lambda t: t < w.cut), labels, std, CPU)
    emb_past = model.encode(past_scrambled.x, past_scrambled.snapshot(w.cut), past_scrambled.num_nodes)
    assert not torch.equal(emb["card"], emb_past["card"])


def test_window_scores_ignore_later_windows(bundle, labels, setup):
    std, _, pg, model, windows = setup
    model.eval()
    w = windows["test"][0]
    base = window_logits(model, pg, w)
    later = _scramble_edges(bundle.full, lambda t: t >= w.cut + 7 * 86_400, seed=3)
    scrambled = PreparedGraph(later, labels, std, CPU)
    assert torch.equal(window_logits(model, scrambled, w), base)


def test_a_transaction_does_not_influence_its_own_embedding(setup):
    _, _, pg, model, windows = setup
    model.eval()
    w = windows["train"][4]
    emb = model.encode(pg.x, pg.snapshot(w.cut), pg.num_nodes)
    assert int((pg.time[w.lo:w.hi] < w.cut).sum()) == 0  # none of the window's own edges is in the snapshot
    assert pg.snapshot(w.cut)[PAYS].shape[1] == w.lo or pg.time[w.lo - 1] < w.cut  # nothing at or after the window start
    assert all(torch.isfinite(v).all() for v in emb.values())


def test_prepared_graph_rejects_bad_inputs(bundle, names, setup):
    std = setup[0]
    with pytest.raises(ValueError, match="labels"):
        PreparedGraph(bundle.full, np.zeros(5), std, CPU)
    shuffled = copy.deepcopy(bundle.full)
    for et in PREFIX_EDGE_TYPES:
        shuffled[et].time = shuffled[et].time.flip(0)
    with pytest.raises(ValueError, match="time order"):
        PreparedGraph(shuffled, np.zeros(shuffled[PAYS].num_edges), std, CPU)


# ---------------------------------------------------------------------------- standardisation and features

def test_standardizer_is_fitted_on_the_train_graph_only(bundle, names, setup):
    std = setup[0]
    other = copy.deepcopy(bundle.train)
    other["card"].x = other["card"].x * 5 + 100
    assert not torch.allclose(Standardizer.fit(other, names).mean["card"], std.mean["card"])
    # the same stats are used for the full graph, whose extra (new) cards therefore do not move them
    z = std.node_inputs(bundle.full)["card"]
    n = bundle.train["card"].num_nodes
    assert torch.allclose(z[:n].mean(0), torch.zeros(z.shape[1]), atol=1e-4)
    spread = z[:n].std(0, unbiased=False)
    constant = bundle.train["card"].x.std(0, unbiased=False) < 1e-6  # centred only: spread stays 0
    assert torch.allclose(spread[~constant], torch.ones(int((~constant).sum())), atol=1e-4)
    assert torch.allclose(spread[constant], torch.zeros(int(constant.sum())), atol=1e-6)


def test_node_feature_modes(bundle, names):
    all_cols = Standardizer.fit(bundle.train, names, "all")
    static = Standardizer.fit(bundle.train, names, "static")
    assert all_cols.in_dims() == {"card": 8, "merchant": 2, "location": 2}
    assert static.in_dims() == {"card": 3, "merchant": 1, "location": 2}  # merchant: constant input
    assert [names["card"][i] for i in selected_columns(names["card"], "static")] == ["age_years", "is_male", "log_city_pop"]
    assert (static.node_inputs(bundle.full)["merchant"] == 1).all()
    with pytest.raises(ValueError, match="node_features"):
        selected_columns(names["card"], "everything")


def test_constant_columns_do_not_produce_nans(bundle, names):
    g = copy.deepcopy(bundle.train)
    g["location"].x[:, 0] = 7.0
    std = Standardizer.fit(g, names, "all")
    z = std.node_inputs(bundle.full)
    assert all(torch.isfinite(v).all() for v in z.values())
    assert float(std.std["location"][0]) == 1.0


def test_edge_inputs_encode_hour_on_a_circle_and_standardise_amount():
    attr = torch.tensor([[2.0, 23.0, 5.0], [2.0, 0.0, 9.0], [4.0, 12.0, 1.0]])
    out = edge_inputs(attr, log_amt_mean=2.0, log_amt_std=2.0)
    assert out.shape == (3, len(EDGE_FEATURES)) and out[:, 0].tolist() == [0.0, 0.0, 1.0]
    assert torch.allclose(out[0, 1:], torch.tensor([np.sin(2 * np.pi * 23 / 24), np.cos(2 * np.pi * 23 / 24)], dtype=torch.float32))
    assert (out[0, 1:] - out[1, 1:]).norm() < 0.3 < (out[1, 1:] - out[2, 1:]).norm()  # 23h is near 0h, far from 12h
    assert edge_inputs(attr, 2.0, 2.0, use_time=True, time_mean=5.0, time_std=4.0).shape[1] == 4


# ---------------------------------------------------------------------------- model

@pytest.mark.parametrize("kind", ["sage", "gat"])
def test_model_forward_and_gradients(bundle, names, labels, kind):
    std, _, pg, model, windows = make_setup(bundle, names, labels, kind=kind)
    w = windows["val"][0]
    logits = window_logits(model, pg, w)
    assert logits.shape == (w.hi - w.lo,) and torch.isfinite(logits).all()
    torch.nn.functional.binary_cross_entropy_with_logits(logits, pg.y[w.lo:w.hi]).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert "category" in model.embeddings and "category" not in model.projections  # no features: learned embedding
    assert set(model.projections) == {"card", "merchant", "location"}


def test_gat_is_larger_and_unknown_kind_is_rejected(bundle, names, labels, setup):
    _, _, _, gat, _ = make_setup(bundle, names, labels, kind="gat")
    assert parameter_count(gat) > parameter_count(setup[3])
    with pytest.raises(ValueError, match="kind"):
        FraudGNN(bundle.full.metadata(), {"card": 8, "merchant": 2, "location": 2}, {t: 3 for t in bundle.full.node_types}, kind="gcn")


# ---------------------------------------------------------------------------- training

def test_pos_weight_comes_from_the_given_training_labels():
    assert pos_weight_from(np.array([0, 0, 0, 1])) == 3.0
    assert pos_weight_from(np.zeros(5)) == 5.0  # no positives: floored at one positive


def test_fit_uses_training_labels_for_pos_weight_and_restores_the_best_epoch(bundle, names, labels):
    std, train_pg, full_pg, model, windows = make_setup(bundle, names, labels)
    cfg = TrainConfig(hidden=HIDDEN, max_epochs=4, patience=10, lr=5e-3)
    result = fit(model, train_pg, full_pg, windows["train_graph"], windows["val"], cfg)
    n_train = bundle.train[PAYS].num_edges
    assert result.pos_weight == pytest.approx(float((labels[:n_train] == 0).sum() / (labels[:n_train] == 1).sum()))
    assert result.epochs_run == 4 and 1 <= result.best_epoch <= 4
    assert result.best_val_pr_auc == pytest.approx(max(h["val_pr_auc"] for h in result.history))
    p, y = predict(model, full_pg, windows["val"])  # weights were reset to the best epoch
    assert train_gnn.pr_auc(y, p) == pytest.approx(result.best_val_pr_auc, abs=1e-4)
    assert result.best_val_pr_auc > y.mean()  # better than the base rate on a learnable task


def test_early_stopping_waits_for_patience_and_keeps_the_best_weights(bundle, names, labels, monkeypatch):
    _, train_pg, full_pg, model, windows = make_setup(bundle, names, labels)
    scores = iter([0.30, 0.50, 0.40, 0.45, 0.20, 0.10])
    monkeypatch.setattr(train_gnn, "pr_auc", lambda y, p: next(scores))
    cfg = TrainConfig(hidden=HIDDEN, max_epochs=6, patience=2)
    result = fit(model, train_pg, full_pg, windows["train_graph"], windows["val"], cfg)
    assert result.best_epoch == 2 and result.epochs_run == 4  # epochs 3 and 4 gave no improvement: stop after 4
    with pytest.raises(ValueError, match="max_epochs"):
        fit(model, train_pg, full_pg, windows["train_graph"], windows["val"], TrainConfig(max_epochs=0))


def test_training_is_repeatable_with_the_same_seed(bundle, names, labels):
    runs = []
    for _ in range(2):
        _, train_pg, full_pg, model, windows = make_setup(bundle, names, labels)
        r = fit(model, train_pg, full_pg, windows["train_graph"], windows["val"], TrainConfig(hidden=HIDDEN, max_epochs=2, patience=5))
        runs.append([h["val_pr_auc"] for h in r.history])
    assert runs[0] == pytest.approx(runs[1], abs=1e-3)


def test_validation_and_test_labels_never_reach_training(bundle, names, labels):
    """Changing validation and test labels must not change a single training step."""
    n_train = bundle.train[PAYS].num_edges
    flipped = labels.copy()
    flipped[n_train:] = 1 - flipped[n_train:]
    losses = []
    for y in (labels, flipped):
        _, train_pg, full_pg, model, windows = make_setup(bundle, names, y)
        r = fit(model, train_pg, full_pg, windows["train_graph"], windows["val"], TrainConfig(hidden=HIDDEN, max_epochs=1, patience=5))
        losses.append(r.history[0]["train_loss"])
    assert losses[0] == pytest.approx(losses[1], abs=1e-6)


# ---------------------------------------------------------------------------- sampling, export, checkpoint, tables

def test_sample_cards_keeps_whole_histories_and_aligned_labels(bundle, labels):
    train_s, full_s, y_s, kept = sample_cards(bundle.train, bundle.full, labels, 0.5, config.SEED)
    ids = bundle.document["node_types"]["card"]["ids"]
    assert len(kept) == 3 and list(kept) == sorted(kept) and full_s["card"].num_nodes == 3
    src = bundle.full[PAYS].edge_index[0].numpy()
    mask = np.isin(src, kept)
    assert full_s[PAYS].num_edges == int(mask.sum()) == len(y_s)
    assert np.array_equal(y_s, labels[mask]) and np.array_equal(full_s[PAYS].time.numpy(), bundle.full[PAYS].time.numpy()[mask])
    assert torch.equal(full_s["card"].x, bundle.full["card"].x[torch.from_numpy(kept)])
    assert full_s["merchant"].num_nodes == bundle.full["merchant"].num_nodes  # other node types are kept whole
    n = train_s[PAYS].num_edges
    assert n == int((full_s[PAYS].split == 0).sum())  # the train subgraph holds exactly the sampled training edges
    assert torch.equal(train_s[PAYS].time, full_s[PAYS].time[:n])
    assert [ids[i] for i in kept] == [ids[i] for i in sorted(kept)]
    with pytest.raises(ValueError, match="fraction"):
        sample_cards(bundle.train, bundle.full, labels, 0.0, 1)


def test_sample_cards_is_seeded(bundle, labels):
    a = sample_cards(bundle.train, bundle.full, labels, 0.5, 7)[3]
    b = sample_cards(bundle.train, bundle.full, labels, 0.5, 7)[3]
    assert np.array_equal(a, b)


def test_export_embeddings_matches_ids_and_names_variants(setup, bundle, tmp_path):
    _, _, full_pg, model, _ = setup
    ids = {t: bundle.document["node_types"][t]["ids"] for t in ("card", "merchant")}
    files = export_embeddings(model, full_pg, ids, tmp_path, TrainConfig(hidden=HIDDEN))
    names_written = sorted(f.name for f in files)
    assert names_written == ["card_emb.npy", "embeddings_info.json", "id_maps.json", "merchant_emb.npy"]
    card, merchant = np.load(tmp_path / "card_emb.npy"), np.load(tmp_path / "merchant_emb.npy")
    assert card.shape == (len(ids["card"]), HIDDEN) and merchant.shape == (len(ids["merchant"]), HIDDEN) and card.dtype == np.float32
    maps = json.loads((tmp_path / "id_maps.json").read_text(encoding="utf-8"))
    assert maps["card"] == ids["card"] and maps["merchant"] == ids["merchant"]
    assert "not for scoring earlier" in json.loads((tmp_path / "embeddings_info.json").read_text(encoding="utf-8"))["snapshot"]
    gat_files = export_embeddings(model, full_pg, ids, tmp_path, TrainConfig(model="gat", hidden=HIDDEN))
    assert "card_emb_gat.npy" in [f.name for f in gat_files] and (tmp_path / "card_emb.npy").exists()
    with pytest.raises(ValueError, match="embeddings but"):
        export_embeddings(model, full_pg, {**ids, "card": ids["card"][:-1]}, tmp_path, TrainConfig(hidden=HIDDEN))


def test_checkpoint_round_trip_reproduces_scores(setup, bundle, tmp_path):
    std, _, full_pg, model, windows = setup
    result = TrainResult(1, 0.5, 1, 1.0, 9.0, parameter_count(model))
    path = save_checkpoint(tmp_path / "m.pt", model, TrainConfig(hidden=HIDDEN), std, bundle.full.metadata(), std.in_dims(), full_pg.num_nodes, result)
    loaded, ckpt = load_checkpoint(path)
    assert ckpt["config"]["hidden"] == HIDDEN and ckpt["versions"]["torch"] == torch.__version__
    w = windows["val"][0]
    model.eval(); loaded.eval()
    assert torch.equal(window_logits(loaded, full_pg, w), window_logits(model, full_pg, w))
    restored = Standardizer.from_dict(ckpt["standardizer"])
    assert restored.in_dims() == std.in_dims() and restored.log_amt == std.log_amt


def test_results_csv_replaces_the_same_run_and_keeps_others(tmp_path):
    def row(model, auc, run="full"):
        return {c: 0 for c in train_gnn.RESULT_COLUMNS} | {"run": run, "model": model, "node_features": "all", "edge_time_index": False,
                                                         "eval_split": "test", "threshold_rule": "fixed_0.5", "pr_auc": auc}
    path = tmp_path / "t.csv"
    update_results_csv([row("sage", 0.1)], path)
    update_results_csv([row("gat", 0.2)], path)
    out = update_results_csv([row("sage", 0.3)], path)
    assert sorted(zip(out["model"], out["pr_auc"])) == [("gat", 0.2), ("sage", 0.3)]


def test_edge_labels_are_tied_to_the_graph_build(bundle, tmp_path):
    doc = bundle.document
    y = np.arange(10) % 2
    path = save_edge_labels(y, doc, tmp_path / "labels.npz")
    assert np.array_equal(load_edge_labels(doc, path), y)
    other = copy.deepcopy(doc)
    other["pays_edge_order"]["trans_num_sha256"]["full"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        load_edge_labels(other, path)
    assert expected_checksum(doc) == doc["pays_edge_order"]["trans_num_sha256"]["full"]


# ---------------------------------------------------------------------------- outputs of the real small run

def _small_files():
    from src.run_gnn import output_paths
    out = output_paths(True)
    return out, [out.results_csv, out.embeddings / "card_emb.npy", out.embeddings / "merchant_emb.npy",
                 out.embeddings / "id_maps.json", out.checkpoints / "gnn_sage.pt"]


def test_small_runs_never_write_where_real_results_go():
    from src.run_gnn import output_paths
    small, real = output_paths(True), output_paths(False)
    assert small.results_csv.is_relative_to(config.PROCESSED_DIR) and small.embeddings.is_relative_to(config.PROCESSED_DIR)
    assert real.results_csv == config.TABLES_DIR / "p2_gnn.csv" and real.embeddings == config.MODELS_DIR / "embeddings"
    assert real.checkpoints == config.MODELS_DIR / "gnn"


@pytest.mark.skipif(not all(p.exists() for p in _small_files()[1]), reason="run python -m src.run_gnn --small first")
def test_small_run_outputs_are_consistent():
    out, _ = _small_files()
    table = pd.read_csv(out.results_csv)
    assert set(table["run"]) == {"small"} and set(table["eval_split"]) == {"validation", "test"}
    assert table["pr_auc"].between(0, 1).all() and (table["pos_weight"] > 1).all()
    maps = json.loads((out.embeddings / "id_maps.json").read_text(encoding="utf-8"))
    assert np.load(out.embeddings / "card_emb.npy").shape[0] == len(maps["card"])
    assert np.load(out.embeddings / "merchant_emb.npy").shape[0] == len(maps["merchant"])
    model, ckpt = load_checkpoint(out.checkpoints / "gnn_sage.pt")
    assert ckpt["config"]["small"] is True and parameter_count(model) == int(table["params"].iloc[0])
