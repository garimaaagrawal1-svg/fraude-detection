"""Build the Phase 2 review pack and check every number in it against the CSV tables.

Usage: python -m src.run_docs_phase2
Writes docs/phase2_review.md, docs/phase2_slides.md and docs/phase2_number_check.md. Exits with status 1 if any
number in the documents is not found in results/tables/*.csv. No model is run or changed.
"""

from __future__ import annotations

import logging
import re
import sys

import pandas as pd

from src import config
from src.evaluation import phase2_check as chk
from src.evaluation.doc_check import check_document, render_report
from src.evaluation.phase2_docs import build_review, build_slides
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

REVIEW_MD = config.DOCS_DIR / "phase2_review.md"
SLIDES_MD = config.DOCS_DIR / "phase2_slides.md"
CHECK_MD = config.DOCS_DIR / "phase2_number_check.md"
PHASES_1_AND_2 = re.compile(r"^p[12]_|^data_summary$|^eda_")


def load_tables() -> dict[str, pd.DataFrame]:
    """Every Phase 1 and Phase 2 CSV in results/tables as a DataFrame keyed by file stem (later phases are left out)."""
    return {p.stem: pd.read_csv(p) for p in sorted(config.TABLES_DIR.glob("*.csv")) if PHASES_1_AND_2.match(p.stem)}


def check(name: str, text: str, tables: dict[str, pd.DataFrame]):
    """Run the independent checker with the Phase 2 constants, derived values and claims."""
    return check_document(name, text, tables, config.ROOT_DIR, constants=chk.constants(), derived_map=chk.derived(tables),
                          claims=chk.claims(tables), review_date=chk.REVIEW_DATE)


def render(reports, tables) -> str:
    """Markdown report of the check."""
    return render_report(reports, tables, title=chk.TITLE, command=chk.COMMAND, constants=chk.constants(), derived_map=chk.derived(tables))


def main() -> int:
    """Generate the documents and the number check; return the process exit status."""
    setup_logging()
    tables = load_tables()
    docs = {REVIEW_MD: build_review(tables), SLIDES_MD: build_slides(tables)}
    for path, text in docs.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        logger.info("Wrote %s", path)
    reports = [check(p.name, text, tables) for p, text in docs.items()]
    CHECK_MD.write_text(render(reports, tables), encoding="utf-8", newline="\n")
    mismatches = [m for r in reports for m in r.mismatches]
    for r in reports:
        logger.info("%s: %d numbers, %d skipped, %d matched in tables, %d matched elsewhere, %d mismatches",
                    r.name, r.numbers, r.skipped, r.matched_scoped, r.matched_global, len(r.mismatches))
    for m in mismatches:
        logger.error("MISMATCH %s", m)
    logger.info("Wrote %s (%s)", CHECK_MD, "PASS" if not mismatches else "FAIL")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
