"""Data pipeline entry point: load, preprocess and split Sparkov and ULB; save Parquet,
fitted transformers and a summary table.

Usage: python -m src.run_data
"""

from __future__ import annotations

import logging

import joblib
import pandas as pd

from src import config
from src.data.load import TARGET, TIME_COLUMN, ULB_TARGET, ULB_TIME, load_sparkov, load_ulb
from src.data.preprocess import (
    fit_sparkov_transformers,
    fit_ulb_scaler,
    preprocess_sparkov,
    transform_sparkov,
    transform_ulb,
)
from src.data.split import Splits, sparkov_time_split, ulb_stratified_split
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

PREPROCESS_DIR = config.MODELS_DIR / "preprocess"
SPARKOV_ENCODER_PATH = PREPROCESS_DIR / "sparkov_category_encoder.joblib"
SPARKOV_SCALER_PATH = PREPROCESS_DIR / "sparkov_scaler.joblib"
ULB_SCALER_PATH = PREPROCESS_DIR / "ulb_scaler.joblib"
SUMMARY_CSV = config.TABLES_DIR / "data_summary.csv"


def processed_path(dataset: str, split: str):
    """Path of a processed split, e.g. ``data/processed/sparkov_train.parquet``."""
    return config.PROCESSED_DIR / f"{dataset}_{split}.parquet"


def summarise(dataset: str, splits: Splits, target: str, time_col: str) -> pd.DataFrame:
    """One row per split: rows, fraud count, fraud rate and time range.

    For ULB the time range is in seconds since the first transaction (the ``Time`` column).
    """
    rows = []
    for name, df in splits.items():
        rows.append({
            "dataset": dataset,
            "split": name,
            "rows": len(df),
            "fraud": int(df[target].sum()),
            "fraud_rate": float(df[target].mean()),
            "start": df[time_col].min(),
            "end": df[time_col].max(),
        })
    return pd.DataFrame(rows)


def run_sparkov() -> pd.DataFrame:
    """Sparkov: load, stateless preprocessing, time split, fit on train, transform, save."""
    train_full = preprocess_sparkov(load_sparkov(config.SPARKOV_TRAIN_CSV))
    test = preprocess_sparkov(load_sparkov(config.SPARKOV_TEST_CSV))
    splits = sparkov_time_split(train_full, test)

    tf = fit_sparkov_transformers(splits.train)
    joblib.dump(tf.category_encoder, SPARKOV_ENCODER_PATH)
    joblib.dump(tf.scaler, SPARKOV_SCALER_PATH)

    for name, df in splits.items():
        out = transform_sparkov(df, tf)
        out.to_parquet(processed_path("sparkov", name), index=False)
        logger.info("Wrote sparkov_%s (%d rows, %d columns)", name, len(out), out.shape[1])
    return summarise("sparkov", splits, TARGET, TIME_COLUMN)


def run_ulb() -> pd.DataFrame:
    """ULB: load, stratified split, fit scaler on train, transform, save."""
    splits = ulb_stratified_split(load_ulb(config.ULB_CSV))
    scaler = fit_ulb_scaler(splits.train)
    joblib.dump(scaler, ULB_SCALER_PATH)
    for name, df in splits.items():
        out = transform_ulb(df, scaler)
        out.to_parquet(processed_path("ulb", name), index=False)
        logger.info("Wrote ulb_%s (%d rows)", name, len(out))
    return summarise("ulb", splits, ULB_TARGET, ULB_TIME)


def main() -> None:
    """Run both pipelines and write ``results/tables/data_summary.csv``."""
    setup_logging()
    config.set_seed()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESS_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.concat([run_sparkov(), run_ulb()], ignore_index=True)
    summary.to_csv(SUMMARY_CSV, index=False)
    logger.info("Wrote %s", SUMMARY_CSV)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
