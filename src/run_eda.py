"""EDA entry point: tables and figures for the Sparkov training split.

Usage: python -m src.run_eda
Writes results/tables/eda_*.csv and results/figures/eda/*.png.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved to disk
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.eda import build_all, save_all  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

EDA_FIGURES_DIR = config.FIGURES_DIR / "eda"
TRAIN_PARQUET = config.PROCESSED_DIR / "sparkov_train.parquet"


def main() -> None:
    """Load the Sparkov train split, build all EDA outputs and save them."""
    setup_logging()
    config.set_seed()
    df = pd.read_parquet(TRAIN_PARQUET)
    logger.info("Loaded %s (%d rows)", TRAIN_PARQUET.name, len(df))
    tables, figures = build_all(df)
    save_all(tables, figures, config.TABLES_DIR, EDA_FIGURES_DIR)
    plt.close("all")


if __name__ == "__main__":
    main()
