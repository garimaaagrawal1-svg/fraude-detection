"""Graph construction entry point: build the train and full transaction graphs.

Usage: python -m src.run_graph   (needs data/processed/sparkov_{train,val,test}.parquet)

Writes data/processed/graph_train.pt, data/processed/graph_full.pt, models/graph/mappings.json and
results/tables/p2_graph_stats.csv. See src/graph/build_graph.py for the schema and for how the train
graph and the full graph differ.
"""

from __future__ import annotations

import logging

import pandas as pd

from src import config
from src.graph.build_graph import INPUT_COLUMNS, SPLITS, build_graphs
from src.graph.io import GRAPH_FULL_PATH, GRAPH_TRAIN_PATH, MAPPINGS_PATH, save_graph, save_mappings
from src.graph.stats import graph_stats
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

STATS_CSV = config.TABLES_DIR / "p2_graph_stats.csv"


def load_frames() -> dict[str, pd.DataFrame]:
    """The processed Sparkov splits, with only the columns the graph needs (no label)."""
    return {s: pd.read_parquet(config.PROCESSED_DIR / f"sparkov_{s}.parquet", columns=list(INPUT_COLUMNS))
            for s in SPLITS}


def main() -> None:
    """Build both graphs, save them with the id mappings, and write the statistics table."""
    setup_logging()
    config.set_seed()
    bundle = build_graphs(load_frames())
    for path, graph in ((GRAPH_TRAIN_PATH, bundle.train), (GRAPH_FULL_PATH, bundle.full)):
        save_graph(graph, path)
        logger.info("Wrote %s", path)
    save_mappings(bundle.document)
    logger.info("Wrote %s", MAPPINGS_PATH)

    stats = pd.concat([graph_stats("train", bundle.train, bundle.merchant_cell_share),
                       graph_stats("full", bundle.full, bundle.merchant_cell_share)], ignore_index=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    stats.to_csv(STATS_CSV, index=False)
    logger.info("Wrote %s", STATS_CSV)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
