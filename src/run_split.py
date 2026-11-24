"""Step 1 entry point: load Sparkov, split by time, save Parquet splits and a summary table.

Usage: python -m src.run_split
"""

from __future__ import annotations

import logging

from src import config
from src.data.load import load_sparkov
from src.data.split import split_summary, time_split
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

SUMMARY_CSV = config.TABLES_DIR / "split_summary.csv"


def main() -> None:
    """Run the load-and-split pipeline and write outputs to data/processed and results/tables."""
    setup_logging()
    config.set_seed()
    train_full = load_sparkov(config.SPARKOV_TRAIN_CSV)
    test = load_sparkov(config.SPARKOV_TEST_CSV)
    splits = time_split(train_full, test)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        path = config.PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(path, index=False)
        logger.info("Wrote %s (%d rows)", path, len(df))

    summary = split_summary(splits)
    summary.to_csv(SUMMARY_CSV, index=False)
    logger.info("Wrote %s\n%s", SUMMARY_CSV, summary.to_string(index=False))


if __name__ == "__main__":
    main()
