"""Build the Phase 1 review pack and check every number in it against the CSV tables.

Usage: python -m src.run_docs
Writes docs/phase1_review.md, docs/phase1_slides.md and docs/phase1_number_check.md. Exits with
status 1 if any number in the documents is not found in results/tables/*.csv.
"""

from __future__ import annotations

import logging
import re
import sys

import pandas as pd

from src import config
from src.evaluation.doc_check import check_document, render_report
from src.evaluation.phase1_docs import build_review, build_slides
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

REVIEW_MD = config.DOCS_DIR / "phase1_review.md"
SLIDES_MD = config.DOCS_DIR / "phase1_slides.md"
CHECK_MD = config.DOCS_DIR / "phase1_number_check.md"


LATER_PHASES = re.compile(r"^p[2-9]_")  # tables of Phase 2 onward belong to their own review pack


def load_tables() -> dict[str, pd.DataFrame]:
    """Every Phase 1 CSV in results/tables as a DataFrame keyed by file stem.

    Later-phase tables (``p2_*``, ``p3_*``, ...) are left out so that the Phase 1 number check only
    matches numbers against Phase 1 results.
    """
    return {p.stem: pd.read_csv(p) for p in sorted(config.TABLES_DIR.glob("*.csv")) if not LATER_PHASES.match(p.stem)}


def main() -> int:
    """Generate the documents and the number check; return the process exit status."""
    setup_logging()
    tables = load_tables()
    docs = {REVIEW_MD: build_review(tables), SLIDES_MD: build_slides(tables)}
    for path, text in docs.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        logger.info("Wrote %s", path)
    reports = [check_document(p.name, text, tables, config.ROOT_DIR) for p, text in docs.items()]
    CHECK_MD.write_text(render_report(reports, tables), encoding="utf-8", newline="\n")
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
