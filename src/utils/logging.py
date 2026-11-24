"""Logging setup shared by all entry points."""

import logging


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a timestamped format (idempotent)."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
