"""Train the transaction-edge GNN and export embeddings.

Usage:
    python -m src.run_gnn --model sage            # full run (GPU if available; Colab notebook runs this)
    python -m src.run_gnn --model gat
    python -m src.run_gnn --small                 # 10% of the cards, CPU, a few epochs: tests the pipeline only
    python -m src.run_gnn --prepare-inputs        # bundle the files Colab needs (data/processed is not in git)

Needs data/processed/graph_{train,full}.pt (``python -m src.run_graph``) and models/graph/mappings.json.
Full run writes models/embeddings/, models/gnn/<model>.pt and results/tables/p2_gnn.csv. A ``--small`` run
writes the same things under data/processed/gnn_small/ (git-ignored) so it can never be mistaken for a result.
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src import config
from src.graph.gnn import EDGE_FEATURES, FraudGNN
from src.graph.io import GRAPH_FULL_PATH, GRAPH_TRAIN_PATH, MAPPINGS_PATH, load_graph, load_mappings
from src.graph.labels import LABELS_PATH, get_edge_labels
from src.graph.temporal import PAYS, PreparedGraph, Standardizer, make_windows, sample_cards
from src.graph.train_gnn import (
    TrainConfig,
    embedding_suffix,
    export_embeddings,
    fit,
    metric_rows,
    predict,
    save_checkpoint,
    update_results_csv,
)
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

SMALL_EPOCHS, SMALL_PATIENCE = 6, 3
COLAB_ZIP = config.PROCESSED_DIR / "gnn_colab_inputs.zip"


@dataclass(frozen=True)
class OutputPaths:
    """Where a run writes its files."""

    embeddings: Path
    checkpoints: Path
    results_csv: Path


def output_paths(small: bool, out_dir: Path | None = None) -> OutputPaths:
    """Real runs write to models/ and results/tables/; small runs to the git-ignored data/processed/gnn_small/.

    ``out_dir`` overrides both: everything goes under that folder (``embeddings/``, ``gnn/``, ``p2_gnn.csv``).
    """
    if out_dir is not None:
        return OutputPaths(out_dir / "embeddings", out_dir / "gnn", out_dir / "p2_gnn.csv")
    if small:
        base = config.PROCESSED_DIR / "gnn_small"
        return OutputPaths(base / "embeddings", base / "gnn", base / "p2_gnn_small.csv")
    return OutputPaths(config.MODELS_DIR / "embeddings", config.MODELS_DIR / "gnn", config.TABLES_DIR / "p2_gnn.csv")


def prepare_inputs(doc: dict) -> Path:
    """Zip the files a Colab run needs (graphs, edge labels, id mappings) with their repo-relative paths."""
    get_edge_labels(doc)  # builds and saves the labels if needed
    files = [GRAPH_TRAIN_PATH, GRAPH_FULL_PATH, LABELS_PATH, MAPPINGS_PATH]
    with zipfile.ZipFile(COLAB_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(config.ROOT_DIR).as_posix())
    logger.info("Wrote %s (%.0f MB)", COLAB_ZIP, COLAB_ZIP.stat().st_size / 1e6)
    return COLAB_ZIP


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["sage", "gat"], default="sage", help="GraphSAGE (default) or GAT")
    parser.add_argument("--small", action="store_true", help="10%% of the cards on CPU with few epochs (pipeline test)")
    parser.add_argument("--epochs", type=int, default=None, help="maximum epochs (default 30, or 6 with --small)")
    parser.add_argument("--patience", type=int, default=None, help="early-stopping patience (default 5, or 3 with --small)")
    parser.add_argument("--window-days", type=int, default=7, help="width of a time window in days")
    parser.add_argument("--node-features", choices=["all", "static"], default="all",
                        help="'static' drops the training-period aggregates (see docs/graph_definition.md)")
    parser.add_argument("--use-time-index", action="store_true", help="also give the head the absolute time index")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available, cpu with --small)")
    parser.add_argument("--output-dir", type=Path, default=None, help="write all outputs under this folder instead of models/ and results/")
    parser.add_argument("--prepare-inputs", action="store_true", help="write the zip of inputs for Colab and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, train, evaluate, and write results, embeddings and the checkpoint."""
    args = parse_args(argv)
    setup_logging()
    config.set_seed()
    doc = load_mappings()
    if args.prepare_inputs:
        prepare_inputs(doc)
        return

    cfg = TrainConfig(model=args.model, window_days=args.window_days, node_features=args.node_features,
                      use_time_index=args.use_time_index, small=args.small,
                      max_epochs=args.epochs or (SMALL_EPOCHS if args.small else TrainConfig.max_epochs),
                      patience=args.patience or (SMALL_PATIENCE if args.small else TrainConfig.patience))
    device = torch.device(args.device or ("cpu" if args.small else ("cuda" if torch.cuda.is_available() else "cpu")))
    logger.info("Run: %s on %s", cfg, device)

    train_g, full_g, labels = load_graph(GRAPH_TRAIN_PATH), load_graph(GRAPH_FULL_PATH), get_edge_labels(doc)
    ids = {t: doc["node_types"][t]["ids"] for t in ("card", "merchant")}
    if cfg.small:
        train_g, full_g, labels, kept = sample_cards(train_g, full_g, labels, cfg.fraction, cfg.seed)
        ids["card"] = [ids["card"][i] for i in kept]
        logger.info("Small run: %d cards, %d transactions", full_g["card"].num_nodes, full_g[PAYS].num_edges)
    n_train = train_g[PAYS].num_edges
    names = {t: doc["node_types"][t]["feature_names"] for t in ("card", "merchant", "location")}
    std = Standardizer.fit(train_g, names, cfg.node_features, cfg.use_time_index)
    train_pg = PreparedGraph(train_g, labels[:n_train], std, device)
    full_pg = PreparedGraph(full_g, labels, std, device)
    train_w = make_windows(train_pg.time, train_pg.split, 0, cfg.window_days)
    val_w = make_windows(full_pg.time, full_pg.split, 1, cfg.window_days)
    test_w = make_windows(full_pg.time, full_pg.split, 2, cfg.window_days)
    logger.info("Windows of %d days: %d train, %d validation, %d test", cfg.window_days, len(train_w), len(val_w), len(test_w))

    torch.manual_seed(cfg.seed)
    model = FraudGNN(full_g.metadata(), std.in_dims(), full_pg.num_nodes, edge_dim=len(EDGE_FEATURES) + int(cfg.use_time_index),
                     hidden=cfg.hidden, layers=cfg.layers, kind=cfg.model, heads=cfg.heads, dropout=cfg.dropout).to(device)
    result = fit(model, train_pg, full_pg, train_w, val_w, cfg)
    val, test = predict(model, full_pg, val_w), predict(model, full_pg, test_w)
    rows = metric_rows(cfg, "small" if cfg.small else "full", result, str(device), (val[1], val[0]), (test[1], test[0]))

    out = output_paths(cfg.small, args.output_dir)
    table = update_results_csv(rows, out.results_csv)
    files = export_embeddings(model, full_pg, ids, out.embeddings, cfg)
    ckpt = save_checkpoint(out.checkpoints / f"gnn_{cfg.model}.pt", model.cpu(), cfg, std, full_g.metadata(), std.in_dims(),
                           full_pg.num_nodes, result)
    shown = table[(table["model"] == cfg.model) & (table["node_features"] == cfg.node_features) & (table["eval_split"] == "test")]
    logger.info("Wrote %s, %s and %d embedding files in %s", out.results_csv, ckpt, len(files), out.embeddings)
    print(shown[["run", "model", "threshold_rule", "precision", "recall", "f1", "roc_auc", "pr_auc"]].to_string(index=False))
    print(f"suffix of embedding files: '{embedding_suffix(cfg.model)}' | best epoch {result.best_epoch} of {result.epochs_run}")


if __name__ == "__main__":
    main()
