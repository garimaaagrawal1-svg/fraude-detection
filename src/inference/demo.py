"""The demo sample for the app: 200 test transactions (100 fraud, 100 genuine) with the complete history of their cards.

Rows come from the processed Sparkov splits. The file has no names, street addresses, job, birth date, zip, city or state, and
no home coordinates: the models only need the derived ``age``, ``is_male`` and ``distance_km``. ``cc_num`` is the synthetic card
number of the Sparkov dataset (it is the key of the saved embeddings), and ``trans_num`` is an id. ``is_fraud`` is the label,
for display only.

Each card's rows run from its first transaction (train period) up to its last demo transaction, so the history of every demo
row is complete and the pipeline reproduces the offline features exactly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

DEMO_PATH = config.ROOT_DIR / "data" / "samples" / "demo_transactions.parquet"
SPLITS = ("train", "val", "test")
COLUMNS: tuple[str, ...] = ("cc_num", "trans_num", "trans_time", "merchant", "category", "amt", "merch_lat", "merch_long", "distance_km",
                            "city_pop", "age", "is_male", "is_fraud", "split", "is_demo")
FORBIDDEN_COLUMNS: tuple[str, ...] = ("first", "last", "street", "dob", "job", "zip", "city", "state", "lat", "long", "gender")
N_CARDS, PER_CARD_PER_CLASS = 10, 10


def select_demo_rows(test: pd.DataFrame, seed: int = config.SEED, n_cards: int = N_CARDS, per_card: int = PER_CARD_PER_CLASS) -> pd.DataFrame:
    """Pick ``per_card`` fraud and ``per_card`` genuine test rows from each of ``n_cards`` random cards.

    Only cards with at least ``per_card`` rows of each class are eligible (cards that appear for the first time in the test period are
    all fraud, so they never qualify). The choice is seeded.
    """
    counts = test.groupby(["cc_num", "is_fraud"]).size().unstack(fill_value=0)
    eligible = sorted(counts.index[(counts.get(0, 0) >= per_card) & (counts.get(1, 0) >= per_card)])
    if len(eligible) < n_cards:
        raise ValueError(f"only {len(eligible)} cards have {per_card} fraud and {per_card} genuine test rows")
    rng = np.random.default_rng(seed)
    cards = rng.choice(eligible, size=n_cards, replace=False)
    picks = []
    for card in cards:
        rows = test[test["cc_num"] == card]
        for label in (1, 0):
            pool = rows[rows["is_fraud"] == label]
            picks.append(pool.loc[rng.choice(pool.index.to_numpy(), size=per_card, replace=False)])
    return pd.concat(picks)


def build_demo_sample(path: Path = DEMO_PATH, seed: int = config.SEED) -> Path:
    """Build and save the demo file from the processed Sparkov splits."""
    cols = [c for c in COLUMNS if c not in ("split", "is_demo")]
    frames = [pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=cols).assign(split=s) for s in SPLITS]
    everything = pd.concat(frames, ignore_index=True)
    demo = select_demo_rows(everything[everything["split"] == "test"], seed)
    last = demo.groupby("cc_num")["trans_time"].max()
    history = everything[everything["cc_num"].isin(last.index) & (everything["trans_time"] <= everything["cc_num"].map(last))].copy()
    history["is_demo"] = history["trans_num"].isin(set(demo["trans_num"]))
    out = history.sort_values(["cc_num", "trans_time", "trans_num"], kind="stable").reset_index(drop=True)[list(COLUMNS)]
    for col in ("cc_num", "trans_num", "merchant", "category", "split"):
        out[col] = out[col].astype(str)
    out["trans_time"] = pd.to_datetime(out["trans_time"]).astype("datetime64[ns]")
    out["is_male"] = out["is_male"].astype("int8")
    out["is_fraud"] = out["is_fraud"].astype("int8")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    logger.info("Wrote %s: %d rows (%d demo transactions, %d cards)", path, len(out), int(out["is_demo"].sum()), out["cc_num"].nunique())
    return path


def load_demo(path: Path = DEMO_PATH) -> pd.DataFrame:
    """Read the demo file."""
    return pd.read_parquet(path)


def transaction_dict(row: pd.Series) -> dict:
    """A demo row as the transaction dict the pipeline takes (no label, no split)."""
    keys = ("cc_num", "trans_num", "trans_time", "merchant", "category", "amt", "merch_lat", "merch_long", "distance_km", "city_pop", "age", "is_male")
    return {k: row[k] for k in keys}
