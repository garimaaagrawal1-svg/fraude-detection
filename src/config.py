"""Project-wide configuration: filesystem paths, the global seed and a seeding helper."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SEED: int = 42

# Paths
ROOT_DIR: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

SRC_DIR: Path = ROOT_DIR / "src"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"
APP_DIR: Path = ROOT_DIR / "app"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TESTS_DIR: Path = ROOT_DIR / "tests"
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
DOCS_DIR: Path = ROOT_DIR / "docs"

# Raw dataset files (Sparkov is primary; ULB is reference for the IEEE baseline only)
SPARKOV_TRAIN_CSV: Path = RAW_DIR / "fraudTrain.csv"
SPARKOV_TEST_CSV: Path = RAW_DIR / "fraudTest.csv"
ULB_CSV: Path = RAW_DIR / "creditcard.csv"

PROJECT_DIRS: tuple[Path, ...] = (
    DATA_DIR,
    RAW_DIR,
    PROCESSED_DIR,
    SRC_DIR,
    NOTEBOOKS_DIR,
    APP_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    TESTS_DIR,
    SCRIPTS_DIR,
    DOCS_DIR,
)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs.

    scikit-learn has no global seed: pass ``random_state=SEED`` to estimators and splitters.

    Args:
        seed: The seed value. Defaults to the project-wide ``SEED`` (42).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # optional: added in a later phase
    except ImportError:
        logger.debug("torch not installed; skipping torch seeding")
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    logger.debug("Global seed set to %d", seed)
