"""Tests for the agent interface, the behaviour agent and the temporal agent.

Unit tests use a small synthetic frame. The last tests check the files written by
``python -m src.run_agents`` and are skipped until it has been run.
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.agents.base import Agent
from src.agents.behaviour_agent import ANOMALY_COLUMN, BEHAVIOUR_FEATURES, BehaviourAgent
from src.agents.temporal_agent import TemporalAgent
from src.features.build import features_path
from src.features.temporal import TEMPORAL_FEATURES

ALL_COLUMNS = sorted({*BEHAVIOUR_FEATURES, *TEMPORAL_FEATURES})


def make_frame(n: int, seed: int) -> pd.DataFrame:
    """Random feature frame; fraud rows (~8%) are shifted in every feature so agents can learn them."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype("int8")
    data = {c: rng.normal(size=n) + 1.5 * y for c in ALL_COLUMNS}
    df = pd.DataFrame(data)
    df.loc[rng.random(n) < 0.1, "amt_zscore"] = np.nan  # undefined values occur in the real features
    df["is_fraud"] = y
    df["trans_num"] = [f"s{seed}-{i}" for i in range(n)]
    return df


@pytest.fixture(scope="module")
def frames():
    return make_frame(4000, 1), make_frame(1500, 2), make_frame(1500, 3)


@pytest.fixture(scope="module")
def fitted(frames):
    train, val, _ = frames
    return BehaviourAgent(n_trees=30).fit(train, val), TemporalAgent().fit(train, val)


def test_agent_is_abstract():
    with pytest.raises(TypeError):
        Agent()


@pytest.mark.parametrize("idx,name", [(0, "behaviour"), (1, "temporal")])
def test_scores_are_probabilities(fitted, frames, idx, name):
    agent = fitted[idx]
    s = agent.score(frames[2])
    assert agent.name == name
    assert s.shape == (len(frames[2]),) and s.dtype == np.float64
    assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1


def test_agents_learn_something(fitted, frames):
    from sklearn.metrics import roc_auc_score
    for agent in fitted:
        assert roc_auc_score(frames[2]["is_fraud"], agent.score(frames[2])) > 0.8


@pytest.mark.parametrize("idx,cls", [(0, BehaviourAgent), (1, TemporalAgent)])
def test_save_load_roundtrip(fitted, frames, tmp_path, idx, cls):
    agent = fitted[idx]
    path = agent.save(tmp_path / "sub" / f"{agent.name}.joblib")
    loaded = cls.load(path)
    np.testing.assert_array_equal(loaded.score(frames[2]), agent.score(frames[2]))


def test_load_rejects_wrong_agent_type(fitted, tmp_path):
    path = fitted[0].save(tmp_path / "b.joblib")
    with pytest.raises(TypeError):
        TemporalAgent.load(path)


def test_unfitted_agent_raises(frames):
    with pytest.raises(RuntimeError):
        TemporalAgent().score(frames[2])


def test_feature_groups_are_separate():
    assert not set(BEHAVIOUR_FEATURES) & set(TEMPORAL_FEATURES)
    assert BehaviourAgent().matrix_columns[-1] == ANOMALY_COLUMN
    assert len(BehaviourAgent().matrix_columns) == len(BEHAVIOUR_FEATURES) + 1
    assert TemporalAgent().matrix_columns == tuple(TEMPORAL_FEATURES)


def test_each_agent_ignores_the_other_agents_features(fitted, frames):
    behaviour, temporal = fitted
    test = frames[2]
    scrambled_temporal = test.assign(**{c: 999.0 for c in TEMPORAL_FEATURES})
    scrambled_behaviour = test.assign(**{c: 999.0 for c in BEHAVIOUR_FEATURES})
    np.testing.assert_array_equal(behaviour.score(scrambled_temporal), behaviour.score(test))
    np.testing.assert_array_equal(temporal.score(scrambled_behaviour), temporal.score(test))


def test_isolation_forest_is_fit_on_genuine_rows_only(frames):
    train, val, _ = frames
    agent = BehaviourAgent(n_trees=30).fit(train, val)
    genuine = train[train["is_fraud"] == 0]
    expected = np.nanmedian(genuine[list(BEHAVIOUR_FEATURES)].to_numpy(), axis=0)
    all_rows = np.nanmedian(train[list(BEHAVIOUR_FEATURES)].to_numpy(), axis=0)
    np.testing.assert_allclose(agent.medians, expected)
    assert not np.allclose(expected, all_rows)  # the fixture really distinguishes the two
    assert agent.anomaly_score(val[val["is_fraud"] == 1]).mean() > agent.anomaly_score(val[val["is_fraud"] == 0]).mean()


def test_validation_labels_only_affect_calibration(frames):
    train, val, test = frames
    a = TemporalAgent().fit(train, val)
    flipped = val.assign(is_fraud=1 - val["is_fraud"])
    b = TemporalAgent().fit(train, flipped)
    np.testing.assert_array_equal(a.raw_score(test), b.raw_score(test))  # model never sees val labels
    assert not np.allclose(a.score(test), b.score(test))


def test_isotonic_calibration_properties(fitted, frames):
    val = frames[1]
    for agent in fitted:
        raw = agent.raw_score(val)
        cal = agent.calibrate(raw)
        assert cal.mean() == pytest.approx(val["is_fraud"].mean(), abs=1e-9)  # isotonic preserves the mean
        order = np.argsort(raw, kind="stable")
        assert (np.diff(cal[order]) >= -1e-12).all()  # monotone in the raw score
        assert agent.calibrate(np.array([-5.0, 5.0])).min() >= 0


# ---------------------------------------------------------------------------- real outputs

def _paths():
    from src.run_agents import agent_path, agent_scores_path
    return agent_path("behaviour"), agent_path("temporal"), agent_scores_path("val"), agent_scores_path("test")


_READY = all(p.exists() for p in _paths()) and features_path("test").exists()


@pytest.mark.skipif(not _READY, reason="run python -m src.run_agents first")
@pytest.mark.parametrize("split", ["val", "test"])
def test_score_files(split):
    from src.run_agents import agent_scores_path
    scores = pd.read_parquet(agent_scores_path(split))
    feats = pd.read_parquet(features_path(split), columns=["trans_num", "is_fraud"])
    base = ["trans_num", "behaviour_risk", "temporal_risk"]
    # run_graph_agent inserts graph_risk before is_fraud; run_agents alone writes the layout without it
    assert list(scores.columns) in (base + ["is_fraud"], base + ["graph_risk", "is_fraud"])
    assert scores["trans_num"].is_unique
    assert scores["trans_num"].tolist() == feats["trans_num"].tolist()
    assert scores["is_fraud"].tolist() == feats["is_fraud"].tolist()
    risks = scores[["behaviour_risk", "temporal_risk"]].to_numpy()
    assert np.isfinite(risks).all() and risks.min() >= 0 and risks.max() <= 1
    if split == "val":  # isotonic fit on val: mean risk equals the val fraud rate
        np.testing.assert_allclose(risks.mean(axis=0), scores["is_fraud"].mean(), atol=1e-6)


@pytest.mark.skipif(not _READY, reason="run python -m src.run_agents first")
def test_saved_agents_reproduce_saved_scores():
    from src.run_agents import agent_scores_path
    b_path, t_path, _, _ = _paths()
    saved = pd.read_parquet(agent_scores_path("test"))
    cols = sorted({"trans_num", "is_fraud", *BEHAVIOUR_FEATURES, *TEMPORAL_FEATURES})
    test = pd.read_parquet(features_path("test"), columns=cols)
    idx = np.random.default_rng(config.SEED).choice(len(test), size=5000, replace=False)
    sample, ref = test.iloc[idx], saved.iloc[idx]
    np.testing.assert_allclose(BehaviourAgent.load(b_path).score(sample), ref["behaviour_risk"], atol=1e-6)
    np.testing.assert_allclose(TemporalAgent.load(t_path).score(sample), ref["temporal_risk"], atol=1e-6)
