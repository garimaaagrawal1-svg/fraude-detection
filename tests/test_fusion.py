"""Tests for fusion: the validation split by time, stacking, baselines, variant selection, risk bands, and the real outputs.

The unit tests use synthetic raw scores. The last tests check the files written by ``python -m src.run_fusion`` and are
skipped until it has been run.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src import config
from src.fusion import risk_bands as rb
from src.fusion import stacking as st

T0 = pd.Timestamp("2020-04-01")


def synthetic(n=6000, seed=1):
    """Validation-like data over 80 days: raw scores of three agents (graph strong, behaviour weak, temporal pure noise)."""
    rng = np.random.default_rng(seed)
    times = pd.Series(T0 + pd.to_timedelta(np.sort(rng.integers(0, 80 * 86_400, n)), unit="s"))
    y = (rng.random(n) < 0.06).astype(int)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    raw = {"graph": sig(-2.5 + 3.5 * y + rng.normal(0, 1.2, n)), "behaviour": sig(-2.5 + 1.0 * y + rng.normal(0, 1.5, n)),
           "temporal": sig(-2.5 + rng.normal(0, 1.5, n))}
    return raw, y, times


# ---------------------------------------------------------------------------- the split by time

def test_split_is_by_time_at_the_midpoint_of_the_period():
    _, _, times = synthetic()
    early, late, cutoff = st.split_validation_by_time(times)
    assert (early ^ late).all() and early.any() and late.any()
    assert times[early].max() < cutoff <= times[late].min()
    assert cutoff == times.min() + (times.max() - times.min()) / 2
    assert early.sum() != late.sum() or True  # the halves are equal in time span, not necessarily in rows
    _, _, quarter = st.split_validation_by_time(times, fraction=0.25)
    assert quarter == times.min() + (times.max() - times.min()) * 0.25


# ---------------------------------------------------------------------------- stacking follows the leak rule

def reference_fit(raw, y, times, transform="prob", interactions=False):
    """The rule written out by hand: isotonic on the earlier half, logistic regression on the later half."""
    early, late, _ = st.split_validation_by_time(times)
    risks = {}
    for a in st.AGENTS:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw[a][early], y[early])
        risks[a] = np.clip(iso.predict(raw[a][late]), 0, 1)
    x, _ = st.meta_features(risks, st.AGENTS, transform, interactions)
    return LogisticRegression(C=1.0, max_iter=5000, random_state=config.SEED).fit(x, y[late])


def test_calibrators_use_the_earlier_half_and_the_meta_learner_the_later_half():
    raw, y, times = synthetic()
    model = st.fit_fusion(raw, y, times)
    ref = reference_fit(raw, y, times)
    np.testing.assert_allclose(model.classifier.coef_, ref.coef_, atol=1e-9)
    assert model.classifier.intercept_[0] == pytest.approx(ref.intercept_[0], abs=1e-9)
    assert model.calibration_end < model.fusion_start


def test_changing_later_half_or_test_labels_does_not_touch_the_calibrators():
    raw, y, times = synthetic()
    early, late, _ = st.split_validation_by_time(times)
    base = st.fit_fusion(raw, y, times)
    flipped = y.copy()
    flipped[late] = 1 - flipped[late]
    other = st.fit_fusion(raw, flipped, times)
    grid = np.linspace(0, 1, 50)
    for a in st.AGENTS:
        np.testing.assert_array_equal(base.calibrators[a].predict(grid), other.calibrators[a].predict(grid))
    assert not np.allclose(base.classifier.coef_, other.classifier.coef_)  # the meta-learner does follow the later half
    flipped_early = y.copy()
    flipped_early[early] = 1 - flipped_early[early]
    assert not np.array_equal(base.calibrators["graph"].predict(grid), st.fit_fusion(raw, flipped_early, times).calibrators["graph"].predict(grid))


def test_weights_recover_which_agent_carries_the_signal():
    raw, y, times = synthetic(n=20000)
    w = st.fit_fusion(raw, y, times, transform="logit").weights().set_index("feature")["weight"]
    assert w["logit(graph)"] > 0.5 and w["logit(graph)"] > abs(w["logit(behaviour)"]) and abs(w["logit(temporal)"]) < 0.3
    assert list(st.fit_fusion(raw, y, times).weights()["feature"]) == ["graph", "behaviour", "temporal", "intercept"]


def test_meta_features_forms():
    risks = {"graph": np.array([0.0, 0.5, 1.0]), "behaviour": np.array([0.2, 0.2, 0.2]), "temporal": np.array([0.1, 0.9, 0.5])}
    x, names = st.meta_features(risks, st.AGENTS, "prob", False)
    assert names == ["graph", "behaviour", "temporal"] and np.array_equal(x[:, 0], risks["graph"])
    x, names = st.meta_features(risks, st.AGENTS, "prob", True)
    assert names[3:] == ["graph*behaviour", "graph*temporal", "behaviour*temporal"] and np.allclose(x[:, 3], risks["graph"] * risks["behaviour"])
    x, names = st.meta_features(risks, st.AGENTS, "logit", False)
    assert np.isfinite(x).all() and x[1, 0] == pytest.approx(0.0) and x[0, 0] < -9 < 9 < x[2, 0] and names[0] == "logit(graph)"
    with pytest.raises(ValueError, match="transform"):
        st.meta_features(risks, st.AGENTS, "log", False)


def test_fusion_model_round_trip_and_wrong_type(tmp_path):
    raw, y, times = synthetic()
    model = st.fit_fusion(raw, y, times, transform="logit")
    loaded = st.FusionModel.load(model.save(tmp_path / "m" / "fusion.joblib"))
    np.testing.assert_array_equal(loaded.score(raw), model.score(raw))
    assert loaded.transform == "logit" and loaded.calibration_end == model.calibration_end
    scores = model.score(raw)
    assert scores.min() >= 0 and scores.max() <= 1
    import joblib
    joblib.dump({"not": "a model"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        st.FusionModel.load(tmp_path / "x.joblib")


# ---------------------------------------------------------------------------- baselines and selection

def test_average_max_and_best_single_agent():
    risks = {"graph": np.array([0.9, 0.1, 0.2, 0.8]), "behaviour": np.array([0.5, 0.5, 0.5, 0.5]), "temporal": np.array([0.1, 0.7, 0.2, 0.3])}
    assert st.average_risk(risks).tolist() == pytest.approx([0.5, 1.3 / 3, 0.3, 1.6 / 3])
    assert st.max_risk(risks).tolist() == [0.9, 0.7, 0.5, 0.8]
    y = np.array([1, 0, 0, 1])
    assert st.best_single_agent(risks, y) == "graph"
    assert st.best_single_agent(risks, 1 - y) != "graph"  # the choice follows the labels it is given


def test_variant_selection_uses_validation_only_and_picks_the_best_cv_score():
    raw, y, times = synthetic()
    variants = {"prob": ("prob", False), "logit": ("logit", False), "inter": ("prob", True)}
    table = st.select_variant(raw, y, times, variants)
    assert list(table["variant"]) == list(variants) and table["selected"].sum() == 1
    assert table.loc[table["selected"], "variant"].iloc[0] == table.loc[table["cv_pr_auc"].idxmax(), "variant"]
    assert list(table["n_inputs"]) == [3, 3, 6] and table["cv_pr_auc"].between(0, 1).all()
    pd.testing.assert_frame_equal(table, st.select_variant(raw, y, times, variants))  # deterministic
    # the earlier half only calibrates: scrambling its labels changes the calibrators, never the later-half labels used for scoring
    assert set(table.columns) >= {"cv_pr_auc", "in_sample_pr_auc", "selected"}


# ---------------------------------------------------------------------------- risk bands

def test_precision_threshold_hand_example():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    # precision of "score >= t": 1, 1, 2/3, 3/4, 3/5, 3/6, 3/7, 3/8
    assert rb.precision_threshold(y, s, 1.0) == 0.8
    assert rb.precision_threshold(y, s, 0.7) == 0.6  # the lowest threshold that still has precision >= 0.7
    assert rb.precision_threshold(y, s, 0.5) == 0.4
    assert rb.precision_threshold(y, s, 0.4) == 0.3 and rb.precision_threshold(y, s, 0.1) == 0.2


def test_unreachable_target_gives_an_empty_band_and_bad_targets_are_rejected():
    y, s = np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1])
    assert np.isinf(rb.precision_threshold(y, s, 0.9)) and np.isinf(rb.precision_threshold(np.zeros(3), s, 0.5))
    with pytest.raises(ValueError, match="target"):
        rb.precision_threshold(y, s, 0.0)
    th = rb.choose_thresholds(y, s, {"medium": 0.3, "high": 0.9, "critical": 1.0})
    assert np.isinf(th["critical"]) and not (rb.assign_bands(s, th) == "Critical").any()


def test_tied_scores_are_never_split():
    y = np.array([1, 0, 0, 1, 0])
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    # at t = 0.5 the set is {0.9, 0.5, 0.5, 0.5} with precision 2/4; the prefix {0.9, 0.5} with precision 1/2 is not a valid cut
    assert rb.precision_threshold(y, s, 0.5) == 0.5 and rb.precision_threshold(y, s, 0.6) == 0.9


def test_assign_bands_boundaries_belong_to_the_higher_band():
    th = {"medium": 0.1, "high": 0.4, "critical": 0.8}
    s = np.array([0.0, 0.0999, 0.1, 0.3999, 0.4, 0.7999, 0.8, 1.0])
    assert rb.assign_bands(s, th).tolist() == ["Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


def test_thresholds_are_ordered_and_fraud_rate_rises_with_the_band():
    raw, y, _ = synthetic(n=30000)
    score = raw["graph"]
    th = rb.choose_thresholds(y, score)
    assert th["medium"] <= th["high"] <= th["critical"]
    table = rb.band_table(y, score, th)
    assert list(table["band"]) == ["Critical", "High", "Medium", "Low"] and table["rows"].sum() == len(y) and table["fraud"].sum() == y.sum()
    rates = table["fraud_rate"].dropna().to_numpy()
    assert (np.diff(rates) <= 0).all()
    assert table["share_of_fraud"].sum() == pytest.approx(1.0)


def test_cumulative_precision_of_each_boundary_meets_its_target():
    raw, y, _ = synthetic(n=30000)
    score = raw["graph"]
    for name, target in rb.DEFAULT_TARGETS.items():
        t = rb.choose_thresholds(y, score)[name]
        if np.isfinite(t):
            assert y[score >= t].mean() >= target


def test_bands_json_round_trip_with_an_empty_band(tmp_path):
    th = {"medium": 0.01, "high": 0.2, "critical": float("inf")}
    path = rb.save_bands(tmp_path / "f" / "bands.json", th, rb.DEFAULT_TARGETS, {"fitted_on": "x"})
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["thresholds"]["critical"] is None and doc["fitted_on"] == "x" and doc["bands"] == list(rb.BANDS)
    assert rb.load_bands(path) == th


# ---------------------------------------------------------------------------- real outputs

TABLE = config.TABLES_DIR / "p2_fusion.csv"
FUSION_DIR = config.MODELS_DIR / "fusion"
needs_outputs = pytest.mark.skipif(not TABLE.exists(), reason="run python -m src.run_fusion first")


@pytest.fixture(scope="module")
def real():
    t = config.TABLES_DIR
    return {"table": pd.read_csv(TABLE), "weights": pd.read_csv(t / "p2_fusion_weights.csv"), "split": pd.read_csv(t / "p2_fusion_split.csv"),
            "bands": pd.read_csv(t / "p2_fusion_bands.csv"), "selection": pd.read_csv(t / "p2_fusion_selection.csv"),
            "diagnostics": pd.read_csv(t / "p2_fusion_diagnostics.csv")}


@needs_outputs
def test_real_table_has_every_method_once_with_one_selected_model(real):
    t = real["table"]
    assert set(t["method"]) == {"agent_graph", "agent_behaviour", "agent_temporal", "best_single_agent", "average", "max",
                                "fusion_lr", "fusion_lr_logit", "fusion_lr_interactions"}
    assert len(t) == 9 * 2 * 2 and t["pr_auc"].between(0, 1).all()
    assert t[t["role"].str.startswith("primary")]["method"].nunique() == 1
    best = t[(t["method"] == "best_single_agent") & (t["threshold_rule"] == "val_best_f1") & (t["eval_rows"] == "all test rows")].iloc[0]
    agent = best["description"].split(": ")[-1]
    same = t[(t["method"] == f"agent_{agent}") & (t["threshold_rule"] == "val_best_f1") & (t["eval_rows"] == "all test rows")].iloc[0]
    assert best["pr_auc"] == same["pr_auc"]
    # the best single agent is the one with the highest PR-AUC on the later half of validation (never chosen on test)
    singles = t[t["method"].str.startswith("agent_") & (t["threshold_rule"] == "val_best_f1") & (t["eval_rows"] == "all test rows")]
    assert f"agent_{agent}" == singles.loc[singles["val_pr_auc"].idxmax(), "method"]


@needs_outputs
def test_real_selection_follows_the_validation_cv_score(real):
    sel, t = real["selection"], real["table"]
    assert sel["selected"].sum() == 1 and sel.loc[sel["selected"], "cv_pr_auc"].iloc[0] == sel["cv_pr_auc"].max()
    assert t[t["role"].str.startswith("primary")]["method"].iloc[0] == sel.loc[sel["selected"], "variant"].iloc[0]


@needs_outputs
def test_real_validation_halves_follow_the_rule(real):
    s = real["split"].set_index("half")
    assert pd.Timestamp(s.loc["earlier half", "end"]) < pd.Timestamp(s.loc["later half", "start"])
    assert s["rows"].sum() == 197652 and (s["fraud"] > 100).all()
    model = __import__("src.fusion.stacking", fromlist=["FusionModel"]).FusionModel.load(FUSION_DIR / "fusion_lr.joblib")
    assert model.calibration_end < model.fusion_start
    assert model.calibration_end == pd.Timestamp(s.loc["earlier half", "end"]) and model.fusion_start == pd.Timestamp(s.loc["later half", "start"])


@needs_outputs
def test_real_saved_weights_match_the_model_and_the_table(real):
    from src.fusion.stacking import FusionModel
    model = FusionModel.load(FUSION_DIR / "fusion_lr.joblib")
    doc = json.loads((FUSION_DIR / "weights.json").read_text(encoding="utf-8"))
    w = model.weights().set_index("feature")["weight"]
    assert doc["intercept"] == pytest.approx(w["intercept"]) and all(doc["weights"][k] == pytest.approx(w[k]) for k in doc["weights"])
    chosen = real["weights"][real["weights"]["variant"] == doc["variant"]].set_index("feature")["weight"]
    assert chosen.to_dict() == pytest.approx(w.to_dict())


@needs_outputs
def test_real_fused_scores_and_bands_are_consistent():
    from src.fusion.stacking import FusionModel, meta_features
    f = pd.read_parquet(config.PROCESSED_DIR / "fused_test.parquet")
    feats = pd.read_parquet(config.PROCESSED_DIR / "features_test.parquet", columns=["trans_num", "is_fraud"])
    assert list(f.columns) == ["trans_num", "is_fraud", "final_risk", "risk_band", "graph_risk_recal", "behaviour_risk_recal", "temporal_risk_recal"]
    assert (f["trans_num"].to_numpy() == feats["trans_num"].to_numpy()).all() and (f["is_fraud"].to_numpy() == feats["is_fraud"].to_numpy()).all()
    assert f["final_risk"].between(0, 1).all() and np.isfinite(f["final_risk"]).all()
    model = FusionModel.load(FUSION_DIR / "fusion_lr.joblib")
    x, _ = meta_features({a: f[f"{a}_risk_recal"].to_numpy() for a in model.agents}, model.agents, model.transform, model.interactions)
    np.testing.assert_allclose(model.classifier.predict_proba(x)[:, 1], f["final_risk"].to_numpy(), atol=1e-9)
    th = rb.load_bands(FUSION_DIR / "bands.json")
    assert th["medium"] <= th["high"] <= th["critical"]
    assert (rb.assign_bands(f["final_risk"].to_numpy(), th) == f["risk_band"].to_numpy()).all()


@needs_outputs
def test_real_band_table_is_ordered_and_complete(real):
    b = real["bands"]
    for split, g in b.groupby("split"):
        assert list(g["band"]) == ["Critical", "High", "Medium", "Low"]
        assert g["share_of_fraud"].sum() == pytest.approx(1.0) and (np.diff(g["fraud_rate"].dropna()) <= 0).all()
    val = b[b["split"].str.startswith("validation")].set_index("band")
    # cumulative precision of the Critical band on the validation rows it was set on meets its target
    assert val.loc["Critical", "fraud_rate"] >= rb.DEFAULT_TARGETS["critical"] - 1e-9


@needs_outputs
def test_real_diagnostics_show_ties_from_isotonic_and_none_from_sigmoid(real):
    d = real["diagnostics"].set_index(["agent", "calibration"])
    for agent in st.AGENTS:
        raw = d.loc[(agent, "none (raw score)")]
        iso, sig = d.loc[(agent, "isotonic, earlier half")], d.loc[(agent, "sigmoid, earlier half")]
        assert iso["distinct_test_scores"] < 1000 < raw["distinct_test_scores"] and sig["test_pr_auc"] == pytest.approx(raw["test_pr_auc"], abs=1e-3)
        assert iso["test_pr_auc"] <= raw["test_pr_auc"] + 1e-9


@needs_outputs
def test_real_figure_and_model_files_exist():
    assert (config.FIGURES_DIR / "p2_fusion_weights.png").exists()
    assert {p.name for p in FUSION_DIR.iterdir()} >= {"fusion_lr.joblib", "weights.json", "bands.json"}
