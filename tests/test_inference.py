"""Tests for the inference pipeline: input handling, the history store, the merchant table, the demo sample, and the pipeline itself.

Unit tests need no models. The pipeline tests need the saved models and the demo sample (``python -m src.run_inference``)
and are skipped without them.
"""

import ast
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.data.preprocess import haversine_km
from src.features.graph_features import MIN_LABELLED
from src.fusion.risk_bands import BANDS
from src.inference import demo as demo_mod
from src.inference.history import HISTORY_COLUMNS, HistoryStore, normalise_history, normalise_transaction
from src.inference.merchant_stats import MerchantStats
from src.inference.pipeline import MODEL_INPUTS, SentinelPipeline

T = pd.Timestamp("2020-08-01 12:00:00")


def base_tx(**over):
    tx = {"cc_num": "4000", "trans_time": T, "merchant": "Acme", "category": "shopping_net", "amt": 25.5, "merch_lat": 40.5, "merch_long": -80.5,
          "city_pop": 1200, "age": 40.0, "is_male": 1, "distance_km": 12.0}
    tx.update(over)
    return tx


def hist_rows(rows):
    """rows: (card, merchant, seconds before T)."""
    return pd.DataFrame({"cc_num": [r[0] for r in rows], "merchant": [r[1] for r in rows], "trans_time": [T - pd.Timedelta(seconds=r[2]) for r in rows],
                         "trans_num": [f"h{i}" for i in range(len(rows))], "amt": 10.0, "category": "home", "distance_km": 5.0,
                         "merch_lat": 40.0, "merch_long": -80.0})


# ---------------------------------------------------------------------------- transaction normalisation

def test_normalise_derives_age_gender_and_distance():
    raw = base_tx(dob="1980-03-09", gender="F", lat=36.0788, long=-81.1781)
    for key in ("age", "is_male", "distance_km"):
        raw.pop(key)
    out = normalise_transaction(raw)
    assert out["age"] == pytest.approx((T - pd.Timestamp("1980-03-09")).days / 365.25, abs=1e-12)  # the formula of the offline pipeline
    assert out["is_male"] == 0.0
    assert out["distance_km"] == pytest.approx(float(haversine_km(36.0788, -81.1781, 40.5, -80.5)))
    assert normalise_transaction({**raw, "gender": "m"})["is_male"] == 1.0


def test_normalise_floors_time_drops_timezones_and_ignores_personal_fields():
    out = normalise_transaction(base_tx(trans_time="2020-08-01T12:00:00.987654+00:00", first="Jane", last="Doe", street="1 Main St", dob="1980-01-01"))
    assert out["trans_time"] == T and out["trans_time"].tzinfo is None
    assert {"first", "last", "street", "dob"}.isdisjoint(out) and out["trans_num"] == "incoming" and out["cc_num"] == "4000"


@pytest.mark.parametrize("change,message", [({"merchant": None}, "missing"), ({"amt": -1}, "non-negative"), ({"amt": float("nan")}, "finite"),
                                            ({"trans_time": "not a time"}, "valid time"), ({"age": None}, "age"), ({"is_male": None}, "is_male"),
                                            ({"distance_km": None}, "distance_km")])
def test_normalise_rejects_bad_transactions(change, message):
    with pytest.raises(ValueError, match=message):
        normalise_transaction(base_tx(**change))


# ---------------------------------------------------------------------------- history

def test_normalise_history_sorts_checks_columns_and_fills_ids():
    h = hist_rows([("a", "m", 30), ("a", "m", 90), ("a", "m", 60)]).drop(columns="trans_num")
    out = normalise_history(h)
    assert out["trans_time"].is_monotonic_increasing and out["trans_num"].is_unique and list(out.columns) == list(HISTORY_COLUMNS)
    with pytest.raises(ValueError, match="distance_km"):
        normalise_history(h.drop(columns="distance_km"))
    empty = normalise_history(None)
    assert len(empty) == 0 and list(empty.columns) == list(HISTORY_COLUMNS)


def test_history_store_returns_only_that_cards_strictly_earlier_rows():
    rows = hist_rows([("a", "m1", 100), ("a", "m2", 50), ("b", "m1", 70), ("a", "m3", 0), ("a", "m4", -50)])
    store = HistoryStore(rows)
    got = store.recent("a", T)
    assert list(got["merchant"]) == ["m1", "m2"]  # the row at exactly T and the later row are excluded; card b is not mixed in
    assert list(store.recent("a", T, max_rows=1)["merchant"]) == ["m2"]  # the latest rows are kept
    assert len(store.recent("nobody", T)) == 0 and len(store) == 5 and sorted(store.cards) == ["a", "b"]


def test_history_store_add_appends_to_the_right_card():
    store = HistoryStore(hist_rows([("4000", "m1", 100)]))
    store.add(base_tx(trans_time=T - pd.Timedelta(seconds=10), merchant="m9", trans_num="x1"))
    assert list(store.recent("4000", T)["merchant"]) == ["m1", "m9"]
    store.add(base_tx(cc_num="5000"))
    assert len(store.recent("5000", T + pd.Timedelta(seconds=1))) == 1


# ---------------------------------------------------------------------------- merchant table

def merchant_tx():
    secs = [0, 10, 20, 30, 40, 50, 60]
    return pd.DataFrame({"cc_num": ["A", "B", "A", "C", "B", "A", "C"], "merchant": ["m1", "m1", "m1", "m1", "m2", "m2", "m2"],
                         "trans_time": [pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=s) for s in secs], "is_fraud": [0, 1, 0, 1, 0, 1, 1]})


def test_merchant_degree_counts_cards_by_their_first_payment_strictly_before(monkeypatch):
    stats = MerchantStats.from_transactions(merchant_tx(), np.array([1, 1, 1, 1, 0, 0, 0], dtype=bool))
    at = lambda s: pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=s)  # noqa: E731
    # m1: card A first paid at 0, B at 10, C at 30
    assert [stats.degree("m1", at(s)) for s in (0, 1, 10, 11, 30, 31, 500)] == [0, 1, 1, 2, 2, 3, 3]
    assert stats.degree("m2", at(45)) == 1 and stats.degree("m2", at(500)) == 3 and stats.degree("unknown", at(500)) == 0


def test_fraud_share_is_frozen_training_share_and_needs_evidence_and_a_later_time(monkeypatch):
    import src.inference.merchant_stats as ms
    monkeypatch.setattr(ms, "MIN_LABELLED", 3)
    tx = merchant_tx()
    train = np.array([1, 1, 1, 1, 0, 0, 0], dtype=bool)  # m1 has 4 training rows (2 fraud); m2 has none
    stats = ms.MerchantStats.from_transactions(tx, train)
    after = pd.Timestamp("2020-02-01")
    assert stats.fraud_share("m1", after) == 0.5 and np.isnan(stats.fraud_share("m2", after)) and np.isnan(stats.fraud_share("nope", after))
    assert np.isnan(stats.fraud_share("m1", pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=30)))  # not after the training period
    flipped = tx.assign(is_fraud=np.where(train, tx["is_fraud"], 1 - tx["is_fraud"]))  # labels outside training are never read
    assert ms.MerchantStats.from_transactions(flipped, train).fraud_share("m1", after) == 0.5


def test_default_evidence_threshold_is_the_graph_feature_one():
    import src.inference.merchant_stats as ms
    assert ms.MIN_LABELLED == MIN_LABELLED == 20


def test_merchant_stats_round_trip(tmp_path):
    stats = MerchantStats.from_transactions(merchant_tx(), np.ones(7, dtype=bool))
    loaded = MerchantStats.load(stats.save(tmp_path / "s" / "m.joblib"))
    when = pd.Timestamp("2020-02-01")
    assert loaded.merchants == stats.merchants and loaded.degree("m1", when) == stats.degree("m1", when) and loaded.train_end == stats.train_end


# ---------------------------------------------------------------------------- demo sample selection (synthetic)

def test_demo_selection_is_balanced_seeded_and_skips_cards_without_both_classes():
    rng = np.random.default_rng(0)
    rows = []
    for card in range(30):
        n_fraud = 12 if card % 3 else 0  # every third card has no fraud
        n_genuine = 40 if card != 4 else 3  # card 4 has too few genuine rows
        for i in range(n_fraud + n_genuine):
            rows.append({"cc_num": f"c{card}", "trans_num": f"c{card}-{i}", "is_fraud": int(i < n_fraud), "trans_time": T + pd.Timedelta(minutes=i)})
    test = pd.DataFrame(rows).reset_index(drop=True)
    picked = demo_mod.select_demo_rows(test, seed=3, n_cards=5, per_card=10)
    assert len(picked) == 100 and picked["is_fraud"].sum() == 50 and picked["cc_num"].nunique() == 5
    assert picked.groupby("cc_num")["is_fraud"].agg(["sum", "size"]).eval("size - sum == sum").all()  # 10 fraud and 10 genuine per card
    assert not set(picked["cc_num"]) & {"c0", "c3", "c4", "c6"}
    again = demo_mod.select_demo_rows(test, seed=3, n_cards=5, per_card=10)
    assert list(picked["trans_num"]) == list(again["trans_num"])
    assert list(picked["trans_num"]) != list(demo_mod.select_demo_rows(test, seed=4, n_cards=5, per_card=10)["trans_num"])
    with pytest.raises(ValueError, match="only"):
        demo_mod.select_demo_rows(test, n_cards=50, per_card=10)


# ---------------------------------------------------------------------------- real demo sample and models

needs_models = pytest.mark.skipif(not (demo_mod.DEMO_PATH.exists() and (config.MODELS_DIR / "inference" / "merchant_stats.joblib").exists()
                                       and (config.MODELS_DIR / "fusion" / "fusion_lr.joblib").exists()
                                       and (config.PROCESSED_DIR / "fused_test.parquet").exists()), reason="run python -m src.run_inference first")


@pytest.fixture(scope="module")
def demo():
    return demo_mod.load_demo()


@pytest.fixture(scope="module")
def demo_rows(demo):
    return demo[demo["is_demo"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def pipeline(demo):
    return SentinelPipeline.load(history_store=HistoryStore(demo))


@pytest.fixture(scope="module")
def offline(demo_rows):
    fused = pd.read_parquet(config.PROCESSED_DIR / "fused_test.parquet").set_index("trans_num").loc[demo_rows["trans_num"]]
    feats = pd.read_parquet(config.PROCESSED_DIR / "features_test.parquet").set_index("trans_num")
    graph = pd.read_parquet(config.PROCESSED_DIR / "graph_features_test.parquet").set_index("trans_num")
    return {"fused": fused, "inputs": feats.join(graph[["card_degree", "merchant_degree", "merchant_fraud_share"]])[list(MODEL_INPUTS)].loc[demo_rows["trans_num"]],
            "count": feats["card_txn_count"].loc[demo_rows["trans_num"]]}


@needs_models
def test_demo_file_is_balanced_small_and_free_of_personal_columns(demo):
    assert set(demo.columns) == set(demo_mod.COLUMNS) and not set(demo.columns) & set(demo_mod.FORBIDDEN_COLUMNS)
    d = demo[demo["is_demo"]]
    assert len(d) == 200 and d["is_fraud"].sum() == 100 and (d["split"] == "test").all() and d["trans_num"].is_unique
    assert demo_mod.DEMO_PATH.stat().st_size < 5_000_000


@needs_models
def test_demo_history_is_complete_so_features_can_match_the_offline_ones(demo, demo_rows, offline):
    earlier = [int(((demo["cc_num"] == r.cc_num) & (demo["trans_time"] < r.trans_time)).sum()) for r in demo_rows.itertuples()]
    assert earlier == offline["count"].astype(int).tolist()  # as many earlier rows in the file as the card really had
    assert set(demo["split"]) == {"train", "val", "test"}


@needs_models
def test_pipeline_loads_with_every_component(pipeline):
    assert set(pipeline.agents) == {"graph", "behaviour", "temporal"} and pipeline.fusion.agents == ("graph", "behaviour", "temporal")
    assert pipeline.thresholds["medium"] <= pipeline.thresholds["high"] <= pipeline.thresholds["critical"] and len(pipeline.history_store) > 0


@needs_models
def test_result_has_the_documented_shape(pipeline, demo_rows):
    r = pipeline.score(demo_mod.transaction_dict(demo_rows.iloc[0]))
    assert set(r) == {"probability", "band", "agent_scores", "features_used"}
    assert isinstance(r["probability"], float) and 0 <= r["probability"] <= 1 and r["band"] in BANDS
    assert set(r["agent_scores"]) == {"graph", "behaviour", "temporal"} and all(0 <= v <= 1 for v in r["agent_scores"].values())
    assert list(r["features_used"]) == [*MODEL_INPUTS, "card_unseen", "merchant_unseen"] and len(r["features_used"]) == 43
    assert all(v is None or isinstance(v, float) for v in r["features_used"].values())


@needs_models
def test_probability_equals_the_offline_fused_score_for_20_rows(pipeline, demo_rows, offline):
    idx = list(range(0, 200, 10))  # 20 rows spread over every card, fraud and genuine
    for i in idx:
        r = pipeline.score(demo_mod.transaction_dict(demo_rows.iloc[i]))
        ref = offline["fused"].iloc[i]
        assert r["probability"] == pytest.approx(ref["final_risk"], abs=1e-9)
        assert r["band"] == ref["risk_band"]
        for agent in r["agent_scores"]:
            assert r["agent_scores"][agent] == pytest.approx(ref[f"{agent}_risk_recal"], abs=1e-9)
        online = pd.Series({k: np.nan if v is None else v for k, v in r["features_used"].items() if k in MODEL_INPUTS})
        pd.testing.assert_series_equal(online, offline["inputs"].iloc[i].astype("float64"), rtol=1e-6, atol=1e-6, check_names=False)


@needs_models
def test_a_known_fraud_scores_higher_than_a_known_genuine_example(pipeline, demo_rows, offline):
    risk = offline["fused"]["final_risk"].to_numpy()
    fraud, genuine = demo_rows["is_fraud"].to_numpy() == 1, demo_rows["is_fraud"].to_numpy() == 0
    typical = lambda mask: np.flatnonzero(mask)[np.argsort(risk[mask])[mask.sum() // 2]]  # the median-scoring example of each class  # noqa: E731
    f, g = (pipeline.score(demo_mod.transaction_dict(demo_rows.iloc[typical(m)])) for m in (fraud, genuine))
    assert f["probability"] > 0.5 > g["probability"] and f["probability"] > 100 * g["probability"]
    assert f["band"] in ("High", "Critical") and g["band"] == "Low"
    scores = np.array([pipeline.score(demo_mod.transaction_dict(r))["probability"] for _, r in demo_rows.iterrows()])
    assert roc_auc_score(demo_rows["is_fraud"], scores) > 0.95


@needs_models
def test_each_transaction_takes_well_under_a_second(pipeline, demo_rows):
    pipeline.score(demo_mod.transaction_dict(demo_rows.iloc[0]))  # first call (embeddings and caches)
    seconds = []
    for i in range(20):
        tx = demo_mod.transaction_dict(demo_rows.iloc[i * 10])
        start = time.perf_counter()
        pipeline.score(tx)
        seconds.append(time.perf_counter() - start)
    assert max(seconds) < 1.0 and np.mean(seconds) < 0.5


@needs_models
def test_a_freshly_loaded_pipeline_scores_its_first_transaction_within_a_second(demo, demo_rows):
    start = time.perf_counter()
    fresh = SentinelPipeline.load(history_store=HistoryStore(demo))
    fresh.score(demo_mod.transaction_dict(demo_rows.iloc[0]))
    assert time.perf_counter() - start < 5.0  # loading everything and the first transaction
    start = time.perf_counter()
    fresh.score(demo_mod.transaction_dict(demo_rows.iloc[1]))
    assert time.perf_counter() - start < 1.0


@needs_models
def test_explicit_history_is_used_and_other_cards_and_later_rows_are_ignored(pipeline, demo, demo_rows):
    row = demo_rows.iloc[57]
    tx = demo_mod.transaction_dict(row)
    from_store = pipeline.score(tx)
    card = demo[demo["cc_num"] == row.cc_num]
    stranger = card.head(1).assign(cc_num="9999", merchant="a merchant only the stranger used", trans_num="stranger-1")  # another card, earlier in time
    messy = pd.concat([demo[demo["cc_num"] != row.cc_num].head(500), stranger, card])  # other cards, and this card's later rows too
    explicit = pipeline.score(tx, history=messy)
    assert explicit["features_used"] == from_store["features_used"]  # every input, including card_degree, ignores the other cards
    assert explicit["probability"] == pytest.approx(from_store["probability"], abs=1e-12)
    assert explicit["features_used"]["card_txn_count"] > 100


@needs_models
def test_no_history_means_a_new_card_and_a_card_with_no_embedding_is_flagged(demo_rows):
    bare = SentinelPipeline.load()  # no history store
    tx = {**demo_mod.transaction_dict(demo_rows.iloc[0]), "cc_num": "0000000000000000", "merchant": "A merchant nobody has seen"}
    r = bare.score(tx)
    f = r["features_used"]
    assert 0 <= r["probability"] <= 1 and r["band"] in BANDS
    assert f["card_txn_count"] == 0.0 and f["card_degree"] == 0.0 and f["merchant_degree"] == 0.0 and f["merchant_fraud_share"] is None
    assert f["card_unseen"] == 1.0 and f["merchant_unseen"] == 1.0 and f["secs_since_prev"] is None and f["is_new_merchant"] == 1.0


@needs_models
def test_cutting_the_history_changes_the_running_statistics(demo, demo_rows):
    tx = demo_mod.transaction_dict(demo_rows.iloc[100])
    pipe = SentinelPipeline.load(history_store=HistoryStore(demo), max_history_rows=50)
    cut = pipe.score(tx)["features_used"]
    full = SentinelPipeline.load(history_store=HistoryStore(demo)).score(tx)["features_used"]
    assert cut["card_txn_count"] == 50 and full["card_txn_count"] > 1000 and cut["card_amt_mean"] != full["card_amt_mean"]
    assert cut["amt"] == full["amt"] and cut["hour"] == full["hour"]  # row-level features do not depend on the history


@needs_models
def test_adding_a_transaction_to_the_store_changes_the_next_ones_history(demo, demo_rows):
    store = HistoryStore(demo)
    pipe = SentinelPipeline.load(history_store=store)
    row = demo_rows.iloc[150]
    before = pipe.score(demo_mod.transaction_dict(row))["features_used"]["card_txn_count"]
    extra = {**demo_mod.transaction_dict(row), "trans_num": "extra", "trans_time": row.trans_time - pd.Timedelta(seconds=5)}
    store.add(extra)
    assert pipe.score(demo_mod.transaction_dict(row))["features_used"]["card_txn_count"] == before + 1


@needs_models
def test_labels_in_the_store_are_never_used(demo, demo_rows):
    flipped = demo.assign(is_fraud=1 - demo["is_fraud"])
    a = SentinelPipeline.load(history_store=HistoryStore(demo)).score(demo_mod.transaction_dict(demo_rows.iloc[3]))
    b = SentinelPipeline.load(history_store=HistoryStore(flipped)).score(demo_mod.transaction_dict(demo_rows.iloc[3]))
    assert a["probability"] == b["probability"]


# ---------------------------------------------------------------------------- no torch

def imported_modules(path):
    """Every module named in an import statement of a source file."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def test_inference_sources_import_neither_torch_nor_the_torch_dependent_graph_modules():
    files = list((config.SRC_DIR / "inference").glob("*.py"))
    assert len(files) >= 5
    for path in files:
        for name in imported_modules(path):
            assert name.split(".")[0] not in ("torch", "torch_geometric"), (path.name, name)
            assert not name.startswith("src.graph") or name == "src.graph.lookup", (path.name, name)


def test_the_agents_and_features_the_pipeline_uses_are_torch_free_by_their_imports():
    # the graph agent must get its embedding lookup from the torch-free module, never from the one that exports embeddings with torch
    names = imported_modules(config.SRC_DIR / "agents" / "graph_agent.py")
    assert "src.graph.lookup" in names and "src.graph.embeddings" not in names
    assert not any(n.split(".")[0] in ("torch", "torch_geometric") for n in imported_modules(config.SRC_DIR / "graph" / "lookup.py"))


@needs_models
def test_loading_and_scoring_never_imports_torch_or_the_graph_libraries():
    code = (
        "import sys\n"
        "from src.inference.pipeline import SentinelPipeline\n"
        "from src.inference.history import HistoryStore\n"
        "from src.inference.demo import load_demo, transaction_dict\n"
        "demo = load_demo()\n"
        "p = SentinelPipeline.load(history_store=HistoryStore(demo))\n"
        "r = p.score(transaction_dict(demo[demo.is_demo].iloc[0]))\n"
        "assert 0 <= r['probability'] <= 1\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.') or m.startswith('torch_geometric')"
        " or m in ('src.graph.embeddings', 'src.graph.train_gnn', 'src.graph.io', 'src.graph.temporal', 'src.graph.build_graph'))\n"
        "print('LOADED', bad)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=config.ROOT_DIR, timeout=300)
    assert done.returncode == 0, done.stderr[-800:]
    assert "LOADED []" in done.stdout, done.stdout
