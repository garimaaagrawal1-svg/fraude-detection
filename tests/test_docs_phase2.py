"""Tests for the Phase 2 review pack: freshness, structure, and that the number checker catches corrupted copies."""

from src import config
from src.evaluation.phase2_docs import FIGURES, build_review, build_slides
from src.run_docs_phase2 import CHECK_MD, REVIEW_MD, SLIDES_MD, check, load_tables, render

TABLES = load_tables()
REVIEW = build_review(TABLES)
SLIDES = build_slides(TABLES)


def mismatches(text: str, name: str) -> list[str]:
    return check(name, text, TABLES).mismatches


def test_documents_on_disk_are_what_the_generator_produces():
    assert REVIEW_MD.read_text(encoding="utf-8") == REVIEW, "run python -m src.run_docs_phase2"
    assert SLIDES_MD.read_text(encoding="utf-8") == SLIDES, "run python -m src.run_docs_phase2"


def test_number_check_report_is_current_and_passes():
    reports = [check(REVIEW_MD.name, REVIEW, TABLES), check(SLIDES_MD.name, SLIDES, TABLES)]
    assert CHECK_MD.read_text(encoding="utf-8") == render(reports, TABLES)
    assert "**Result: PASS**" in CHECK_MD.read_text(encoding="utf-8")
    assert not any(r.mismatches for r in reports)
    assert all(r.numbers > 50 for r in reports) and all(r.claims for r in reports)


def test_only_phase_1_and_2_tables_are_used():
    assert "p2_comparison" in TABLES and "p1_agents" in TABLES
    assert not any(k.startswith(("p3_", "p4_")) for k in TABLES)


def test_review_has_every_required_part():
    for part in ("# Phase 2 Review", "**Student:**", "**Guide:**", "**Date:**", "**Phase:**", "## 1. Objectives", "## 2. Method", "### 2.1 Graph design",
                 "### 2.2 GNN setup", "### 2.3 Hybrid graph agent", "### 2.4 Fusion", "### 2.5 Ablation and comparison", "## 3. Results", "### 3.6 Main comparison",
                 "## 4. Figures", "## 5. What improved since Phase 1", "## 6. Observations", "## 7. Problems faced", "## 8. Plan for Phase 3"):
        assert part in REVIEW, part
    assert "## Slide 11: Plan for Phase 3" in SLIDES and "Slide 8: Comparison with confidence intervals" in SLIDES


def test_every_results_table_names_its_source_file():
    lines = REVIEW.splitlines()
    n_tables = 0
    for i, line in enumerate(lines):
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip() and set(lines[i + 1].strip()) <= set("|-: "):
            if "Path" in line:  # the figure list
                continue
            heading = [x for x in lines[:i] if x.strip()][-1]
            n_tables += 1
            assert heading.startswith("Source: `"), f"table at line {i + 1} has no Source line"
            for name in [p for p in heading.split("`")[1::2]]:
                assert (config.TABLES_DIR / name).exists(), name
    assert n_tables >= 15


def test_figures_exist_and_are_embedded():
    for path, _ in FIGURES:
        assert (config.ROOT_DIR / path).exists()
        assert f"`{path}`" in REVIEW and f"](../{path})" in REVIEW


def test_headline_numbers_are_the_csv_numbers():
    comp = TABLES["p2_comparison"]
    comp = comp[comp["eval_rows"] == "all test rows"].set_index("model")["pr_auc"]
    for model in ("ieee_baseline", "xgboost_engineered", "sentinel_fusion"):
        assert f"{comp[model]:.4f}" in REVIEW and f"{comp[model]:.4f}" in SLIDES


def test_honest_findings_are_stated():
    assert "did **not** improve" in REVIEW and "below plain XGBoost" in REVIEW
    assert "hurt" in REVIEW and "Fusion rule written after seeing a test table" in REVIEW


def test_checker_flags_a_changed_table_value_and_accepts_the_original():
    assert mismatches(REVIEW, REVIEW_MD.name) == []
    assert mismatches(REVIEW.replace("0.9469 |", "0.9496 |", 1), REVIEW_MD.name)


def test_checker_flags_a_changed_prose_number_a_count_and_a_sign():
    assert mismatches(REVIEW.replace("a gain of 0.0664", "a gain of 0.0646", 1), REVIEW_MD.name)
    assert mismatches(REVIEW.replace("class-weighted XGBoost on 171 inputs", "class-weighted XGBoost on 170 inputs", 1), REVIEW_MD.name)
    assert mismatches(REVIEW.replace("a difference of -0.0186", "a difference of 0.0186", 1), REVIEW_MD.name)
    assert mismatches(SLIDES.replace("XGBoost on 171 inputs", "XGBoost on 172 inputs", 1), SLIDES_MD.name)


def test_checker_flags_a_wrong_interval_verdict_and_a_missing_figure():
    wrong = REVIEW.replace("which excludes zero).\n- The fusion is not", "which includes zero).\n- The fusion is not", 1)
    assert wrong != REVIEW and mismatches(wrong, REVIEW_MD.name)
    assert mismatches(REVIEW.replace("p2_ablation.png", "p2_missing.png", 1), REVIEW_MD.name)
