"""Tests for the Streamlit app: rules (read-only, no datasets), headline logic, and every page rendering.

Pages are run with Streamlit's AppTest, which executes the real page scripts without a browser.
"""

import sys
import tomllib

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config

APP_DIR = config.ROOT_DIR / "app"
PAGES = ["pages/1_Data.py", "pages/2_Baselines.py", "pages/3_Agents.py", "pages/4_Live_Scoring.py",
         "pages/5_Fraud_Network.py", "pages/6_Model_Comparison.py"]
sys.path.insert(0, str(APP_DIR))  # pages import sentinel_ui the way `streamlit run app/app.py` does

import sentinel_ui as ui  # noqa: E402

_RESULTS_READY = all((config.TABLES_DIR / f"{n}.csv").exists() for n in (
    "data_summary", "p1_baselines", "p1_features", "p1_agents", "eda_figure_notes"))
_PHASE2_READY = _RESULTS_READY and all((config.TABLES_DIR / f"{n}.csv").exists() for n in ("p2_comparison", "p2_ablation")) \
    and (config.ROOT_DIR / "data" / "samples" / "demo_transactions.parquet").exists() \
    and (config.ROOT_DIR / "models" / "fusion" / "fusion_lr.joblib").exists()
needs_results = pytest.mark.skipif(not _PHASE2_READY, reason="run the pipeline scripts first (through python -m src.run_inference)")


def run(script: str) -> AppTest:
    return AppTest.from_file(str(APP_DIR / script), default_timeout=120).run()


# ---------------------------------------------------------------------------- rules

def test_app_reads_neither_datasets_nor_torch_geometric():
    forbidden = ["data/raw", "data/processed", "data\\\\", "fraudTrain", "fraudTest", "creditcard",
                 "PROCESSED_DIR", "RAW_DIR", "torch_geometric", "read_parquet"]
    for path in APP_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for word in forbidden:
            assert word not in text, f"{path.name} mentions {word!r}"


def test_app_paths_are_limited_to_results_and_models():
    assert ui.TABLES.parent == ui.RESULTS and ui.RESULTS.name == "results"
    assert ui.MODELS.name == "models"
    assert ui.TABLES.is_relative_to(ui.ROOT) and ui.MODELS.is_relative_to(ui.ROOT)


def test_theme_config_exists_in_project_root():
    cfg = tomllib.loads((config.ROOT_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert {"primaryColor", "backgroundColor", "textColor"} <= set(cfg["theme"])
    assert cfg["theme"]["primaryColor"] == ui.BLUE


def test_pages_exist_with_expected_names():
    for page in ["app.py", *PAGES]:
        assert (APP_DIR / page).exists()


# ---------------------------------------------------------------------------- headline logic

def _baselines():
    return pd.DataFrame({
        "dataset": ["sparkov", "sparkov", "ulb"], "model": ["random_forest", "xgboost", "random_forest"],
        "strategy": ["class_weight", "none", "smote"], "pr_auc": [0.80, 0.85, 0.99],
        "val_pr_auc": [0.90, 0.70, 0.95]})


def _features(val=0.95, pr=0.97):
    return pd.DataFrame({
        "feature_set": ["basic", "basic+engineered", "basic+engineered"], "model": ["xgboost"] * 3,
        "strategy": ["class_weight"] * 3, "eval_rows": [ui.ALL_TEST_ROWS, ui.ALL_TEST_ROWS, "test rows, card has >= 100 earlier transactions"],
        "pr_auc": [0.82, pr, 0.5], "val_pr_auc": [0.88, val, 0.99]})


def test_headline_picks_by_validation_not_test():
    h = ui.headline_numbers(_baselines(), _features())
    assert h["baseline"]["pr_auc"] == 0.80  # best validation PR-AUC (0.90), not best test PR-AUC (0.85)
    assert h["baseline"]["label"] == "Random forest + class weights"
    assert h["current"]["pr_auc"] == 0.97 and h["gain"] == pytest.approx(0.17)
    assert "engineered" in h["current"]["label"]


def test_headline_ignores_other_datasets_and_subsets():
    h = ui.headline_numbers(_baselines(), _features())
    assert h["baseline"]["pr_auc"] != 0.99  # the ULB row
    assert h["current"]["pr_auc"] != 0.5  # the 100+ history subset row


def test_headline_current_is_never_below_baseline():
    h = ui.headline_numbers(_baselines(), _features(val=0.5, pr=0.3))
    assert h["current"] == h["baseline"] and h["gain"] == 0
    assert ui.headline_numbers(_baselines(), None)["gain"] == 0


def test_missing_table_stops_page_with_hint():
    def script():
        import streamlit as st

        import sentinel_ui as u
        u.require_table("no_such_table", "python -m nothing")
        st.write("page body")

    at = AppTest.from_function(script).run()
    assert "no_such_table.csv" in at.error[0].value and "python -m nothing" in at.error[0].value
    assert not at.markdown  # nothing after the stop


# ---------------------------------------------------------------------------- pages

@needs_results
@pytest.mark.parametrize("script", ["app.py", *PAGES])
def test_page_renders_without_errors_and_has_footer(script):
    at = run(script)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error and not at.warning
    assert any(ui.FOOTER in m.value for m in at.markdown)


@needs_results
def test_overview_shows_headline_and_dataset_tables():
    at = run("app.py")
    comp = pd.read_csv(config.TABLES_DIR / "p2_comparison.csv")
    comp = comp[comp["eval_rows"] == ui.ALL_TEST_ROWS].set_index("model")["pr_auc"]
    assert [m.label for m in at.metric] == ["IEEE-style baseline", "XGBoost + engineered features", "Sentinel fusion"]
    assert [m.value for m in at.metric] == [f"{comp[k]:.4f}" for k in ("ieee_baseline", "xgboost_engineered", "sentinel_fusion")]
    assert len(at.dataframe) == 2
    summary = pd.read_csv(config.TABLES_DIR / "data_summary.csv")
    assert len(at.dataframe[0].value) == (summary["dataset"] == "sparkov").sum()
    assert at.dataframe[1].value["To"].str.endswith(" s").all()  # ULB periods are seconds


@needs_results
def test_data_page_shows_every_figure_with_its_note():
    at = run("pages/1_Data.py")
    notes = pd.read_csv(config.TABLES_DIR / "eda_figure_notes.csv")
    assert [s.value for s in at.subheader] == list(notes["title"])
    text = " ".join(m.value for m in at.markdown)
    for observation in notes["observation"]:
        assert observation in text


@needs_results
def test_baselines_filters_change_the_table():
    base = pd.read_csv(config.TABLES_DIR / "p1_baselines.csv")
    at = run("pages/2_Baselines.py")
    per_dataset = base[(base["dataset"] == "sparkov") & (base["threshold_rule"] == "val_best_f1")]
    assert len(at.dataframe[0].value) == len(per_dataset)
    assert list(at.dataframe[0].value["PR-AUC"]) == sorted(at.dataframe[0].value["PR-AUC"], reverse=True)

    at.selectbox[0].select("ulb").run()
    assert not at.exception and len(at.dataframe[0].value) == len(base[(base["dataset"] == "ulb") & (base["threshold_rule"] == "val_best_f1")])

    at.multiselect[0].set_value(["xgboost"]).run()
    assert set(at.dataframe[0].value["Model"]) == {"XGBoost"}

    at.multiselect[1].set_value([]).run()
    assert not at.exception and any("No results match" in i.value for i in at.info)


@needs_results
def test_baselines_threshold_switch_keeps_pr_auc():
    at = run("pages/2_Baselines.py")
    before = at.dataframe[0].value.set_index(["Model", "Strategy"])["PR-AUC"]
    at.selectbox[1].select("fixed_0.5").run()
    after = at.dataframe[0].value.set_index(["Model", "Strategy"])["PR-AUC"]
    assert not at.exception
    pd.testing.assert_series_equal(before.sort_index(), after.sort_index())  # PR-AUC ignores the threshold


@needs_results
def test_baselines_feature_comparison_matches_table():
    feats = pd.read_csv(config.TABLES_DIR / "p1_features.csv")
    at = run("pages/2_Baselines.py")
    shown = {m.label: m.value for m in at.metric}
    for key, label in (("basic", "PR-AUC, basic features"), ("basic+engineered", "PR-AUC, basic + engineered")):
        expected = feats[(feats["feature_set"] == key) & (feats["eval_rows"] == ui.ALL_TEST_ROWS)]["pr_auc"].iloc[0]
        assert shown[label] == f"{expected:.4f}"


@needs_results
def test_agents_page_lists_both_agents_and_filters():
    agents = pd.read_csv(config.TABLES_DIR / "p1_agents.csv")
    at = run("pages/3_Agents.py")
    table = at.dataframe[0].value
    assert list(table["Agent"]) == ["Behaviour agent", "Temporal agent"]
    expected = agents[(agents["eval_rows"] == ui.ALL_TEST_ROWS) & (agents["threshold_rule"] == "val_best_f1")]
    assert list(table["PR-AUC"]) == pytest.approx(list(expected["pr_auc"]))
    at.selectbox[1].select("fixed_0.5").run()
    assert not at.exception and set(at.dataframe[0].value["Threshold"]) == {0.5}


@needs_results
def test_navigation_switches_pages():
    at = run("app.py")
    for page, title in zip(PAGES, ["Data", "Baselines", "Agents", "Live scoring", "Fraud network", "Model comparison"]):
        at.switch_page(page).run()
        assert not at.exception and [t.value for t in at.title] == [title]


# ---------------------------------------------------------------------------- Phase 2 pages

def test_app_has_no_training_and_pages_use_the_pipeline():
    live = (APP_DIR / "pages" / "4_Live_Scoring.py").read_text(encoding="utf-8")
    assert "get_pipeline" in live and ".fit(" not in live
    for path in APP_DIR.rglob("*.py"):
        assert ".fit(" not in path.read_text(encoding="utf-8"), path.name


@needs_results
def test_live_scoring_matches_the_offline_fused_score():
    at = run("pages/4_Live_Scoring.py")
    assert not at.exception, [e.value for e in at.exception]
    assert [r.value for r in at.radio][0] == "Random"
    from src.run_inference import offline_reference
    offline = offline_reference(pd.Series([at.selectbox[0].value]))["fused"]["final_risk"].iloc[0]
    big = [m.value for m in at.markdown if "font-size:3.6rem" in m.value][0]
    assert f"{offline:.2%}" in big  # the page shows the offline fused probability of the unedited transaction
    assert any("risk</span>" in m.value for m in at.markdown)
    assert len(at.dataframe[0].value) == 15 and set(at.dataframe[0].value["Fraud"]) <= {"", "fraud"}


@needs_results
def test_live_scoring_filter_and_edit_change_the_result():
    at = run("pages/4_Live_Scoring.py")
    at.radio[0].set_value("Fraud").run()
    assert not at.exception
    demo = ui.load_demo_sample()
    chosen = demo[demo["trans_num"] == at.selectbox[0].value].iloc[0]
    assert chosen["is_fraud"] == 1 and bool(chosen["is_demo"])
    before = [m.value for m in at.markdown if "font-size:3.6rem" in m.value][0]
    at.number_input[0].set_value(0.5).run()  # a 50 cent amount should not look like the recorded fraud
    after = [m.value for m in at.markdown if "font-size:3.6rem" in m.value][0]
    assert not at.exception and before != after
    assert any("may no longer apply" in c.value for c in at.caption)


def test_network_two_hop_counts_by_hand():
    import network_view as nv
    rows = [("A", "m1", 0, 10), ("A", "m1", 1, 20), ("A", "m2", 0, 5), ("B", "m1", 1, 7), ("B", "m3", 1, 9), ("C", "m2", 0, 4), ("C", "m9", 1, 1)]
    sample = pd.DataFrame(rows, columns=["cc_num", "merchant", "is_fraud", "amt"])
    sub, counts = nv.two_hop(nv.edge_table(sample), "A")
    assert counts == {"merchants": 2, "other_cards": 2, "card_fraud_tx": 1, "card_fraud_merchants": 1,
                      "linked_fraud_cards": 1, "linked_fraud_tx": 1}  # only B shares fraud merchant m1; C's fraud is elsewhere
    assert set(sub["merchant"]) == {"m1", "m2"}  # 2 hops: m3 and m9 are 3 hops away
    assert nv.two_hop(nv.edge_table(sample), "A", max_merchants=1)[1]["merchants"] == 1
    assert nv.two_hop(nv.edge_table(sample), "A", max_merchants=1)[0].query("cc_num == 'A'")["merchant"].tolist() == ["m1"]  # fraud merchant first


def test_network_html_colours_fraud_edges_red():
    import network_view as nv
    sample = pd.DataFrame({"cc_num": ["A", "A", "B"], "merchant": ["m1", "m2", "m1"], "is_fraud": [1, 0, 0], "amt": [1.0, 2.0, 3.0]})
    sub, _ = nv.two_hop(nv.edge_table(sample), "A")
    html = nv.draw(sub, "A")
    assert ui.RED in html and ui.EDGE_GREY in html and ui.BLUE in html


@needs_results
def test_network_and_comparison_pages_show_the_tables():
    at = run("pages/5_Fraud_Network.py")
    demo = ui.load_demo_sample()
    card = at.selectbox[0].value
    assert len(at.metric) == 4 and int(at.metric[0].value) == int(demo[demo["cc_num"] == card]["is_fraud"].sum())
    at = run("pages/6_Model_Comparison.py")
    comp = pd.read_csv(config.TABLES_DIR / "p2_comparison.csv")
    comp = comp[comp["eval_rows"] == ui.ALL_TEST_ROWS]
    assert list(at.dataframe[0].value["PR-AUC"]) == pytest.approx(list(comp["pr_auc"]))
    assert list(at.dataframe[0].value["Low"]) == pytest.approx(list(comp["pr_auc_ci_low"]))
    at.radio[0].set_value("By transaction").run()
    assert not at.exception and list(at.dataframe[0].value["Low"]) == pytest.approx(list(comp["pr_auc_ci_low_rows"]))
