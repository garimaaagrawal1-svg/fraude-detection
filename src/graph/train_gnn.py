"""Training, evaluation and export for the transaction-edge GNN.

Training windows come from the train graph, one gradient step per window (windows visited in a seeded random
order each epoch). Every window is scored from the snapshot of edges before it starts (see ``temporal``).
Validation and test windows are scored on the full graph the same way. The loss is binary cross-entropy with
``pos_weight = negatives / positives`` of the training edges. Early stopping watches validation PR-AUC.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric
from sklearn.metrics import average_precision_score

from src import config
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.graph.gnn import FraudGNN, parameter_count
from src.graph.lookup import embedding_suffix
from src.graph.temporal import PreparedGraph, Window

logger = logging.getLogger(__name__)

RESULT_COLUMNS = ["run", "model", "node_features", "edge_time_index", "eval_split", "threshold_rule", "threshold",
                  "precision", "recall", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp", "n_edges", "n_fraud",
                  "best_epoch", "epochs_run", "train_s", "pos_weight", "params", "window_days", "seed", "device"]


@dataclass
class TrainConfig:
    """Everything that defines one training run (saved in the checkpoint)."""

    model: str = "sage"
    hidden: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    window_days: int = 7
    max_epochs: int = 30
    patience: int = 5
    node_features: str = "all"
    use_time_index: bool = False
    seed: int = config.SEED
    small: bool = False
    fraction: float = 0.1


@dataclass
class TrainResult:
    """Outcome of :func:`fit`."""

    best_epoch: int
    best_val_pr_auc: float
    epochs_run: int
    train_seconds: float
    pos_weight: float
    params: int
    history: list[dict] = field(default_factory=list)


def pos_weight_from(labels: np.ndarray) -> float:
    """``negatives / positives`` of the training labels (positives floored at 1)."""
    labels = np.asarray(labels)
    positives = int((labels == 1).sum())
    return float((labels == 0).sum() / max(positives, 1))


def window_logits(model: FraudGNN, pg: PreparedGraph, w: Window) -> torch.Tensor:
    """Logits of the edges of window ``w``, from embeddings of the snapshot before the window."""
    emb = model.encode(pg.x, pg.snapshot(w.cut), pg.num_nodes)
    sl = slice(w.lo, w.hi)
    return model.classify(emb, pg.src[sl], pg.dst[sl], pg.edge_feat[sl])


@torch.no_grad()
def predict(model: FraudGNN, pg: PreparedGraph, windows: list[Window]) -> tuple[np.ndarray, np.ndarray]:
    """Fraud probabilities and labels of all edges in ``windows`` (concatenated in time order)."""
    model.eval()
    probs, labels = [], []
    for w in windows:
        probs.append(torch.sigmoid(window_logits(model, pg, w)).cpu())
        labels.append(pg.y[w.lo:w.hi].cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision, or -1 when there is no positive to rank (so early stopping never picks it)."""
    return float(average_precision_score(y, p)) if y.sum() > 0 else -1.0


def fit(model: FraudGNN, train_pg: PreparedGraph, full_pg: PreparedGraph, train_windows: list[Window],
        val_windows: list[Window], cfg: TrainConfig) -> TrainResult:
    """Train with weighted BCE and early stopping on validation PR-AUC; leaves ``model`` at its best weights."""
    if cfg.max_epochs < 1:
        raise ValueError("max_epochs must be at least 1")
    pos_weight = pos_weight_from(train_pg.y.cpu().numpy())  # the train graph holds only training edges
    loss_weight = torch.tensor(pos_weight, device=train_pg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    best_state, best_epoch, best_score, history = None, 0, -np.inf, []
    start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for i in rng.permutation(len(train_windows)):
            w = train_windows[int(i)]
            logits = window_logits(model, train_pg, w)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, train_pg.y[w.lo:w.hi], pos_weight=loss_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        p, y = predict(model, full_pg, val_windows)
        score = pr_auc(y, p)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_pr_auc": score, "seconds": time.perf_counter() - t0})
        logger.info("epoch %d: train loss %.4f, validation PR-AUC %.4f (%.1fs)", epoch, history[-1]["train_loss"], score, history[-1]["seconds"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        elif epoch - best_epoch >= cfg.patience:
            logger.info("early stopping: no improvement for %d epochs (best epoch %d)", cfg.patience, best_epoch)
            break
    model.load_state_dict(best_state)
    return TrainResult(best_epoch, best_score, len(history), time.perf_counter() - start, pos_weight, parameter_count(model), history)


def metric_rows(cfg: TrainConfig, run: str, result: TrainResult, device: str, val: tuple[np.ndarray, np.ndarray],
                test: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    """Rows of ``p2_gnn.csv``: validation and test metrics at 0.5 and at the validation best-F1 threshold.

    ``val`` and ``test`` are ``(labels, probabilities)``. The threshold is chosen on validation and applied to
    test; validation rows are in-sample for early stopping and the threshold.
    """
    threshold = best_f1_threshold(*val)
    rows = []
    for split, (y, p) in (("validation", val), ("test", test)):
        for rule, thr in (("fixed_0.5", 0.5), ("val_best_f1", threshold)):
            rows.append({"run": run, "model": cfg.model, "node_features": cfg.node_features, "edge_time_index": cfg.use_time_index,
                         "eval_split": split, "threshold_rule": rule, **compute_metrics(y, p, thr), "n_edges": len(y),
                         "n_fraud": int(y.sum()), "best_epoch": result.best_epoch, "epochs_run": result.epochs_run,
                         "train_s": round(result.train_seconds, 1), "pos_weight": result.pos_weight, "params": result.params,
                         "window_days": cfg.window_days, "seed": cfg.seed, "device": device})
    return rows


def update_results_csv(rows: list[dict], path: Path) -> pd.DataFrame:
    """Write ``rows`` into the results CSV, replacing earlier rows of the same (run, model, node_features, edge_time_index)."""
    new = pd.DataFrame(rows)[RESULT_COLUMNS]
    keys = ["run", "model", "node_features", "edge_time_index"]
    if path.exists():
        old = pd.read_csv(path)
        mask = old[keys].astype(str).apply(tuple, axis=1).isin(set(new[keys].astype(str).apply(tuple, axis=1)))
        new = pd.concat([old[~mask], new], ignore_index=True)[RESULT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------------------- export

@torch.no_grad()
def export_embeddings(model: FraudGNN, full_pg: PreparedGraph, ids: dict[str, list[str]], out_dir: Path, cfg: TrainConfig) -> list[Path]:
    """Save card and merchant embeddings of the full graph with every edge (end of the data) and the id maps.

    ``ids`` lists the card and merchant keys in node order; each embedding file must have one row per id.
    These are final-snapshot embeddings: they use edges up to the end of the test period, so they describe the
    nodes "now" and must not be used to score earlier transactions (use the checkpoint and snapshots for that).
    """
    model.eval()
    emb = model.encode(full_pg.x, full_pg.snapshot(full_pg.end_cut()), full_pg.num_nodes)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = embedding_suffix(cfg.model)
    paths = []
    for node_type in ("card", "merchant"):
        matrix = emb[node_type].cpu().numpy().astype("float32")
        if matrix.shape[0] != len(ids[node_type]):
            raise ValueError(f"{node_type}: {matrix.shape[0]} embeddings but {len(ids[node_type])} ids")
        path = out_dir / f"{node_type}_emb{suffix}.npy"
        np.save(path, matrix)
        paths.append(path)
    (out_dir / "id_maps.json").write_text(json.dumps({"source": "models/graph/mappings.json", "card": ids["card"], "merchant": ids["merchant"]}, indent=1), encoding="utf-8", newline="\n")
    info = {"model": cfg.model, "dim": cfg.hidden, "rows": "node id order of id_maps.json", "files": [p.name for p in paths],
            "snapshot": "all edges of graph_full (end of the test period); not for scoring earlier transactions",
            "node_features": cfg.node_features, "seed": cfg.seed}
    info_path = out_dir / f"embeddings_info{suffix}.json"
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    return [*paths, out_dir / "id_maps.json", info_path]


def save_checkpoint(path: Path, model: FraudGNN, cfg: TrainConfig, standardizer, metadata, in_dims: dict, num_nodes: dict,
                    result: TrainResult) -> Path:
    """Save weights and everything needed to rebuild the model and its inputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "standardizer": standardizer.to_dict(),
                "metadata": metadata, "in_dims": in_dims, "num_nodes": num_nodes, "best_epoch": result.best_epoch,
                "val_pr_auc": result.best_val_pr_auc, "versions": {"torch": torch.__version__,
                                                                   "torch_geometric": torch_geometric.__version__}}, path)
    return path


def load_checkpoint(path: Path) -> tuple[FraudGNN, dict]:
    """Rebuild a model from :func:`save_checkpoint` output; returns ``(model, checkpoint dict)``."""
    ckpt = torch.load(path, weights_only=False)
    c = ckpt["config"]
    model = FraudGNN(ckpt["metadata"], ckpt["in_dims"], ckpt["num_nodes"], hidden=c["hidden"], layers=c["layers"],
                     kind=c["model"], heads=c["heads"], dropout=c["dropout"],
                     edge_dim=3 + int(c["use_time_index"]))
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt
