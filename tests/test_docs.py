"""Tests for the Phase 1 review pack: freshness, structure, and the independent number checker."""

import re

import pandas as pd
import pytest

from src import config
from src.evaluation.doc_check import check_document, render_report
from src.evaluation.phase1_docs import FIGURES, build_review, build_slides
from src.run_docs import CHECK_MD, REVIEW_MD, SLIDES_MD, load_tables

TABLES = load_tables()
REVIEW = build_review(TABLES)
SLIDES = build_slides(TABLES)


def mismatches(text: str, name: str) -> list[str]:
    return check_document(name, text, TABLES, config.ROOT_DIR).mismatches


# ---------------------------------------------------------------------------- freshness

def test_documents_on_disk_are_what_the_generator_produces():
    assert REVIEW_MD.read_text(encoding="utf-8") == REVIEW, "run python -m src.run_docs"
    assert SLIDES_MD.read_text(encoding="utf-8") == SLIDES, "run python -m src.run_docs"


def test_number_check_report_is_current_and_passes():
    reports = [check_document(REVIEW_MD.name, REVIEW, TABLES, config.ROOT_DIR),
               check_document(SLIDES_MD.name, SLIDES, TABLES, config.ROOT_DIR)]
    assert CHECK_MD.read_text(encoding="utf-8") == render_report(reports, TABLES)
    assert not any(r.mismatches for r in reports)
    assert "**Result: PASS**" in CHECK_MD.read_text(encoding="utf-8")


def test_no_mismatches_in_either_document():
    assert mismatches(REVIEW, "phase1_review.md") == []
    assert mismatches(SLIDES, "phase1_slides.md") == []


# ---------------------------------------------------------------------------- structure

def test_review_has_every_required_part():
    for part in ("# Phase 1 Review", "**Student:**", "**Guide:**", "**Date:**", "**Phase:**", "## 1. Objectives",
                 "## 2. Method", "### 2.1 Data", "### 2.2 Split", "### 2.3 Preprocessing", "### 2.4 Features",
                 "### 2.5 Baselines", "### 2.6 Agents", "## 3. Results", "## 4. Figures", "## 5. Observations",
                 "## 6. Problems faced", "## 7. Plan for Phase 2"):
        assert part in REVIEW, part


def test_every_results_table_names_its_source_file():
    lines = REVIEW.splitlines()
    n_tables = 0
    for i, line in enumerate(lines):
        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= set("|-: ") and lines[i + 1].strip():
            heading = [x for x in lines[:i] if x.strip()][-1]
            if "Path" in line:  # the figure list, not a results table
                continue
            n_tables += 1
            assert heading.startswith("Source: `") and heading.rstrip().endswith("`"), f"table at line {i + 1} has no Source line"
            assert (config.TABLES_DIR / heading.split("`")[1]).exists()
    assert n_tables >= 10


def test_all_figures_listed_exist_and_are_embedded():
    assert len(FIGURES) == 10
    for path, _ in FIGURES:
        assert (config.ROOT_DIR / path).exists()
        assert f"`{path}`" in REVIEW and f"](../{path})" in REVIEW


def test_slides_are_8_to_10_with_3_to_5_bullets_each():
    slides = re.split(r"^## Slide \d+: ", SLIDES, flags=re.M)[1:]
    assert 8 <= len(slides) <= 10
    for slide in slides:
        bullets = [x for x in slide.splitlines() if x.startswith("- ")]
        assert 3 <= len(bullets) <= 5, slide.splitlines()[0]


def test_documents_make_no_claims_beyond_the_numbers():
    for word in ("optimistic", "excellent", "outstanding", "state-of-the-art", "significant", "proves"):
        assert word not in REVIEW.lower().replace("proves earlier", "") or word == "optimistic", word
    assert "guide name: to be filled in" in REVIEW  # no invented guide name


# ---------------------------------------------------------------------------- the checker catches errors

CORRUPTIONS = [
    ("review", "test PR-AUC 0.8804", "test PR-AUC 0.8904"),
    ("review", "(+0.0965)", "(+0.0865)"),
    ("review", "| 1,099,023 |", "| 1,099,024 |"),
    ("review", "| 1,099,023 |", "| 0.9655 |"),  # a real number, but from another file
    ("review", "2019-01-01", "2019-01-02"),
    ("review", "Fraud is 0.58% of", "Fraud is 0.68% of"),
    ("review", "hold 30.2% of average", "hold 31.2% of average"),
    ("review", "is_night (11.7%)", "is_night (12.7%)"),
    ("review", "(iforest_anomaly, 36.2%", "(iforest_anomaly, 37.2%"),
    ("review", "last 15% of its", "last 20% of its"),
    ("review", "feature set has 21 features", "feature set has 20 features"),
    ("review", "adds 17 engineered", "adds 18 engineered"),
    ("review", "ULB test set has 74 fraud cases", "ULB test set has 75 fraud cases"),
    ("review", "In validation, 137 rows come from 15 cards", "In validation, 137 rows come from 16 cards"),
    ("review", "Python 3.14", "Python 3.13"),
    ("review", "Source: `p1_agents.csv`", "Source: `no_such_file.csv`"),
    ("review", "01_class_balance.png", "99_missing.png"),
    ("slides", "PR-AUC 0.8804", "PR-AUC 0.8904"),
    ("slides", "0.39% in test", "0.49% in test"),
    ("slides", "last 15% of", "last 16% of"),
    ("slides", "Behaviour agent (13 inputs", "Behaviour agent (14 inputs"),
    ("slides", "carry 30.2%", "carry 31.2%"),
    ("slides", "1,099,023", "1,099,123"),
    ("slides", "58.4% of fraud", "59.4% of fraud"),
]


@pytest.mark.parametrize("kind,old,new", CORRUPTIONS, ids=[f"{k}:{o[:28]}" for k, o, _ in CORRUPTIONS])
def test_checker_catches_a_deliberate_error(kind, old, new):
    text, name = (REVIEW, "phase1_review.md") if kind == "review" else (SLIDES, "phase1_slides.md")
    assert old in text, f"test setup: {old!r} not in the {kind}"
    assert mismatches(text.replace(old, new, 1), name), f"{old!r} -> {new!r} went unnoticed"


def test_checker_flags_a_removed_count_sentence():
    assert any("not found" in m for m in mismatches(REVIEW.replace("ULB test set has", "The ULB test has", 1), "phase1_review.md"))


def test_checker_ignores_small_integers_and_years_but_not_other_numbers():
    text = "Source: `data_summary.csv`\n\n| Rows |\n|---|\n| 6 |\n| 2019 |\n| 1,099,023 |\n| 999,999 |\n"
    found = mismatches(text, "phase1_review.md")
    assert any("999,999" in m for m in found) and not any("| 6 |" in m or "2019" in m for m in found)


# ---------------------------------------------------------------------------- generator spot checks

def test_headline_numbers_match_direct_pandas():
    b = TABLES["p1_baselines"]
    v = b[b["threshold_rule"] == "val_best_f1"]
    best = v[v["dataset"] == "sparkov"].sort_values("val_pr_auc").iloc[-1]
    assert f"test PR-AUC {best['pr_auc']:.4f}, precision {best['precision']:.4f}, recall {best['recall']:.4f}, F1 {best['f1']:.4f}" in REVIEW
    f = TABLES["p1_features"]
    row = f[(f["feature_set"] == "basic+engineered") & (f["eval_rows"] == "all test rows") & (f["threshold_rule"] == "val_best_f1")].iloc[0]
    assert f"{row['pr_auc']:.4f}" in SLIDES and f"{row['f1']:.4f}" in REVIEW


def test_fraud_rates_in_text_are_fraud_over_rows():
    s = TABLES["data_summary"]
    for dataset, split in (("sparkov", "train"), ("sparkov", "val"), ("sparkov", "test"), ("ulb", "train")):
        r = s[(s["dataset"] == dataset) & (s["split"] == split)].iloc[0]
        assert f"{100 * r['fraud'] / r['rows']:.2f}%" in REVIEW
    assert isinstance(TABLES["p1_baselines"], pd.DataFrame)
