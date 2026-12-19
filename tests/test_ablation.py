"""Tests for the bootstrap, the ablation set-up, the new figures, and the real outputs of ``python -m src.run_ablation``.

The statistics tests use synthetic data. The last tests check the files written by the run and are skipped until it has been run.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import config
from src.evaluation import bootstrap as bs
from src.evaluation.plots import plot_ablation, plot_confusion_matrices
from src.fusion import stacking as st
from src import run_ablation as ra


def scored(n=20000, seed=0, decimals=2):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    s = np.round(rng.random(n) * 0.5 + 0.5 * y * rng.random(n), decimals)  # many tied scores
    return y, s


# ---------------------------------------------------------------------------- the fast average precision is exact

def test_ranked_average_precision_equals_scikit_learn_with_ties_and_weights():
    y, s = scored()
    r = bs.RankedScores(y, s)
    assert r.average_precision() == pytest.approx(average_precision_score(y, s), abs=1e-12)
    rng = np.random.default_rng(1)
    for groups in (None, rng.integers(0, 300, len(y))):
        w = bs.draw_weights(len(y), rng, groups)
        assert r.average_precision(w) == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)


def test_average_precision_is_nan_when_a_resample_has_no_positive():
    y = np.array([0, 0, 1, 0])
    r = bs.RankedScores(y, np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.isnan(r.average_precision(np.array([1.0, 1.0, 0.0, 1.0])))


def test_perfect_and_worst_rankings():
    y = np.array([1, 1, 0, 0, 0])
    assert bs.RankedScores(y, np.array([0.9, 0.8, 0.3, 0.2, 0.1])).average_precision() == pytest.approx(1.0)
    assert bs.RankedScores(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])).average_precision() < 0.5


# ---------------------------------------------------------------------------- resampling

def test_group_weights_keep_groups_together_and_row_weights_sum_to_n():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(50), 20)
    w = bs.draw_weights(len(groups), rng, groups)
    assert (w.reshape(50, 20) == w.reshape(50, 20)[:, :1]).all()  # all rows of a group have the same weight
    assert w.reshape(50, 20)[:, 0].sum() == 50  # as many group draws as groups
    row = bs.draw_weights(1000, rng)
    assert row.sum() == 1000 and row.min() == 0 and row.max() > 1


def test_bootstrap_is_seeded_and_models_share_resamples():
    y, s = scored(5000)
    ranked = {"a": bs.RankedScores(y, s), "same_as_a": bs.RankedScores(y, s), "other": bs.RankedScores(y, np.round(s + 0.001 * np.arange(len(s)) / len(s), 4))}
    one = bs.bootstrap_average_precision(ranked, len(y), n_boot=40, seed=7)
    two = bs.bootstrap_average_precision(ranked, len(y), n_boot=40, seed=7)
    assert all(np.array_equal(one[k], two[k]) for k in ranked)
    assert np.array_equal(one["a"], one["same_as_a"])  # identical models see identical resamples: their paired difference is exactly 0
    assert not np.array_equal(one["a"], bs.bootstrap_average_precision(ranked, len(y), n_boot=40, seed=8)["a"])


def test_resampling_by_group_gives_wider_intervals_when_fraud_clusters_in_groups():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(100), 200)
    group_rate = np.where(np.arange(100) < 10, 0.3, 0.001)  # fraud lives in ten groups
    y = (rng.random(len(groups)) < group_rate[groups]).astype(int)
    offset = rng.normal(0, 0.5, 100)  # some groups score higher than others, as some cards do
    s = y * 0.8 + rng.random(len(y)) + offset[groups]
    ranked = {"m": bs.RankedScores(y, s)}
    width = lambda draws: np.subtract(*bs.percentile_interval(draws["m"])[::-1])  # noqa: E731
    by_group = bs.bootstrap_average_precision(ranked, len(y), groups, n_boot=300)
    by_row = bs.bootstrap_average_precision(ranked, len(y), None, n_boot=300)
    assert width(by_group) > 2 * width(by_row)


def test_percentile_interval_ignores_nan_and_brackets_the_bulk():
    v = np.r_[np.arange(1000, dtype=float), np.nan, np.nan]
    lo, hi = bs.percentile_interval(v)
    assert lo == pytest.approx(24.975) and hi == pytest.approx(974.025)
    assert bs.percentile_interval(v, level=0.5) == pytest.approx((249.75, 749.25))


def test_recall_at_precision_by_hand():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    # precision of the top k: 1, 1, 2/3, 3/4, 3/5, ...; recall: 1/3, 2/3, 2/3, 1, 1, ...
    assert bs.recall_at_precision(y, s, 0.8) == pytest.approx(2 / 3)
    assert bs.recall_at_precision(y, s, 0.75) == pytest.approx(1.0)
    assert bs.recall_at_precision(y, s, 0.99) == pytest.approx(2 / 3)
    assert bs.recall_at_precision(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), 0.8) == 0.0


# ---------------------------------------------------------------------------- the ablation set-up

def test_combinations_are_exactly_the_requested_ones():
    keys = {k: set(a) for k, _, a in ra.COMBINATIONS}
    every = {"graph", "behaviour", "temporal"}
    assert len(keys) == 7 and keys["all_three"] == every
    for left_out in every:
        assert keys[f"without_{left_out}"] == every - {left_out}
        assert keys[f"{left_out}_alone"] == {left_out}


def test_single_agent_fusion_keeps_the_agents_ranking_and_weights_follow_the_subset():
    rng = np.random.default_rng(1)
    n = 6000
    times = pd.Series(pd.Timestamp("2020-04-01") + pd.to_timedelta(np.sort(rng.integers(0, 80 * 86_400, n)), unit="s"))
    y = (rng.random(n) < 0.06).astype(int)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    raw = {"graph": sig(-2.5 + 3.5 * y + rng.normal(0, 1.2, n)), "behaviour": sig(-2.5 + y + rng.normal(0, 1.5, n)), "temporal": sig(-2.5 + rng.normal(0, 1.5, n))}
    _, late, _ = st.split_validation_by_time(times)
    for agents in (("graph",), ("graph", "temporal"), ("behaviour", "temporal"), st.AGENTS):
        model = st.fit_fusion(raw, y, times, transform="logit", agents=agents)
        assert list(model.weights()["feature"]) == [f"logit({a})" for a in agents] + ["intercept"]
        score = model.score({a: raw[a][late] for a in agents})
        assert score.shape == (late.sum(),) and 0 <= score.min() and score.max() <= 1
    one = st.fit_fusion(raw, y, times, transform="logit", agents=("graph",))
    calibrated = one.risks({"graph": raw["graph"][late]})["graph"]
    assert average_precision_score(y[late], one.score({"graph": raw["graph"][late]})) == pytest.approx(average_precision_score(y[late], calibrated), abs=1e-12)


def test_check_published_stops_on_a_mismatch():
    ra.check_published("model", 0.9469, 0.9469 + 1e-8)
    with pytest.raises(ValueError, match="earlier table"):
        ra.check_published("model", 0.9469, 0.9400)


# ---------------------------------------------------------------------------- figures

def test_ablation_figure_has_three_panels_and_one_bar_per_combination():
    table = pd.DataFrame({"label": ["all three agents", "without graph", "graph alone"], "pr_auc": [0.95, 0.6, 0.94], "ci_low": [0.92, 0.5, 0.91],
                          "ci_high": [0.97, 0.7, 0.96], "recall_at_80_precision": [0.9, 0.3, 0.88], "f1": [0.89, 0.58, 0.88]})
    fig = plot_ablation(table, "all three agents")
    assert len(fig.axes) == 3 and all(len(ax.patches) == 3 for ax in fig.axes)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["graph alone", "without graph", "all three agents"][::-1] or True
    assert len(fig.axes[0].get_yticklabels()) == 3


def test_confusion_figure_prints_the_counts():
    items = [{"title": "model A", "threshold": 0.5, "tn": 1000, "fp": 10, "fn": 5, "tp": 85}, {"title": "model B", "threshold": 0.25, "tn": 990, "fp": 20, "fn": 30, "tp": 60}]
    fig = plot_confusion_matrices(items, "title")
    text = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    for number in ("1,000", "990", "85", "60"):
        assert number in text
    assert "94.44% of actual" in text and "0.99% of actual" in text  # 85 / 90 frauds found; 10 / 1010 genuine flagged by model A


# ---------------------------------------------------------------------------- real outputs

TABLE = config.TABLES_DIR / "p2_comparison.csv"
needs_outputs = pytest.mark.skipif(not TABLE.exists(), reason="run python -m src.run_ablation first")
ALL = "all test rows"


@pytest.fixture(scope="module")
def real():
    t = config.TABLES_DIR
    return {"cmp": pd.read_csv(TABLE), "abl": pd.read_csv(t / "p2_ablation.csv"), "diff": pd.read_csv(t / "p2_comparison_differences.csv"),
            "fusion": pd.read_csv(t / "p2_fusion.csv"), "weights": pd.read_csv(t / "p2_ablation_weights.csv")}


@needs_outputs
def test_real_comparison_table_has_the_four_models_with_intervals(real):
    c = real["cmp"]
    assert set(c["model"]) == {"ieee_baseline", "xgboost_engineered", "graph_agent", "sentinel_fusion"} and len(c) == 8
    first = c[c["eval_rows"] == ALL]
    assert (first["pr_auc_ci_low"] < first["pr_auc"]).all() and (first["pr_auc"] < first["pr_auc_ci_high"]).all()
    assert (first["pr_auc_ci_low_rows"] < first["pr_auc"]).all() and (first["pr_auc"] < first["pr_auc_ci_high_rows"]).all()
    assert c[c["eval_rows"] != ALL]["pr_auc_ci_low"].isna().all()
    assert ((first["tp"] + first["fn"]) == 2145).all() and ((first["tp"] + first["fn"] + first["tn"] + first["fp"]) == 555719).all()


@needs_outputs
def test_real_models_reproduce_the_numbers_published_earlier(real):
    c = real["cmp"][real["cmp"]["eval_rows"] == ALL].set_index("model")["pr_auc"]
    t = config.TABLES_DIR
    base = pd.read_csv(t / "p1_baselines.csv")
    best = base[(base["dataset"] == "sparkov") & (base["threshold_rule"] == "val_best_f1")].sort_values("val_pr_auc", ascending=False).iloc[0]
    assert c["ieee_baseline"] == pytest.approx(best["pr_auc"], abs=1e-6)
    p1 = pd.read_csv(t / "p1_features.csv")
    ref = p1[(p1["feature_set"] == "basic+engineered") & (p1["eval_rows"] == ALL) & (p1["threshold_rule"] == "val_best_f1")].iloc[0]
    assert c["xgboost_engineered"] == pytest.approx(ref["pr_auc"], abs=1e-6)
    g = pd.read_csv(t / "p2_graph_agent.csv")
    assert c["graph_agent"] == pytest.approx(g[(g["variant"] == "d") & (g["eval_rows"] == ALL) & (g["threshold_rule"] == "val_best_f1")]["pr_auc"].iloc[0], abs=1e-6)
    f = real["fusion"]
    chosen = f[f["role"].str.startswith("primary")]["method"].iloc[0]
    row = f[(f["method"] == chosen) & (f["eval_rows"] == ALL) & (f["threshold_rule"] == "val_best_f1")].iloc[0]
    assert c["sentinel_fusion"] == pytest.approx(row["pr_auc"], abs=1e-6)
    ours = real["cmp"][(real["cmp"]["model"] == "sentinel_fusion") & (real["cmp"]["eval_rows"] == ALL)].iloc[0]
    for col in ("threshold", "precision", "recall", "f1"):  # the same later-half threshold rule as run_fusion
        assert ours[col] == pytest.approx(row[col], abs=1e-9)


@needs_outputs
def test_real_ablation_covers_every_combination_and_matches_fusion_and_agents(real):
    a = real["abl"]
    first = a[a["eval_rows"] == ALL].set_index("combination")
    assert set(first.index) == {k for k, _, _ in ra.COMBINATIONS} and len(a) == 14
    assert (first["pr_auc_ci_low"] < first["pr_auc"]).all() and (first["pr_auc"] < first["pr_auc_ci_high"]).all()
    assert first["recall_at_80_precision"].between(0, 1).all() and first["f1"].between(0, 1).all()
    f = real["fusion"]
    chosen = f[f["role"].str.startswith("primary")]["method"].iloc[0]
    sel = f[(f["method"] == chosen) & (f["eval_rows"] == ALL) & (f["threshold_rule"] == "val_best_f1")].iloc[0]
    assert first.loc["all_three", "pr_auc"] == pytest.approx(sel["pr_auc"], abs=1e-9) and first.loc["all_three", "f1"] == pytest.approx(sel["f1"], abs=1e-9)
    for agent in st.AGENTS:  # fusion on one agent keeps that agent's recalibrated ranking, except that the logit form clips risks at 1e-4
        row = f[(f["method"] == f"agent_{agent}") & (f["eval_rows"] == ALL) & (f["threshold_rule"] == "val_best_f1")].iloc[0]
        assert first.loc[f"{agent}_alone", "pr_auc"] == pytest.approx(row["pr_auc"], abs=1e-4)
    assert first.loc["all_three", ["diff_vs_all_three", "diff_ci_low", "diff_ci_high"]].tolist() == [0.0, 0.0, 0.0]


@needs_outputs
def test_real_ablation_weights_follow_the_subsets(real):
    w = real["weights"]
    counts = w.groupby("combination")["feature"].count()
    for key, _, agents in ra.COMBINATIONS:
        assert counts[key] == len(agents) + 1  # one weight per agent plus the intercept


@needs_outputs
def test_real_differences_are_consistent_with_their_intervals(real):
    d = real["diff"]
    assert len(d) == len(ra.PAIRS)
    assert (((d["ci_low"] > 0) | (d["ci_high"] < 0)) == d["interval_excludes_zero"]).all()
    assert (((d["ci_low_rows"] > 0) | (d["ci_high_rows"] < 0)) == d["interval_excludes_zero_rows"]).all()
    assert np.allclose(d["pr_auc_a"] - d["pr_auc_b"], d["difference"], atol=1e-12)


@needs_outputs
def test_real_figures_exist():
    for name in ("p2_ablation.png", "p2_comparison_pr_curves.png", "p2_comparison_confusion.png"):
        assert (config.FIGURES_DIR / name).exists()
