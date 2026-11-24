"""P1 baselines: 6 classifiers x 4 imbalance strategies + soft-voting ensemble, on Sparkov and ULB.

Usage:
    python -m src.run_baselines                      # full run
    python -m src.run_baselines --datasets ulb       # one dataset
    python -m src.run_baselines --models logreg xgboost --max-train-rows 50000   # quick check

Outputs: results/tables/p1_baselines.csv, results/figures/p1_pr_curves_<dataset>.png,
models/baselines/<dataset>_best.joblib (+ .json metadata). Thresholds are chosen on validation
(best F1) and applied to test; the best model per dataset is chosen by validation PR-AUC.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import matplotlib

matplotlib.use("Agg")  # headless
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    DEFAULT_THRESHOLD,
    best_f1_threshold,
    compute_metrics,
)
from src.evaluation.plots import plot_pr_curves  # noqa: E402
from src.features.basic import FEATURES, XY, load_xy  # noqa: E402
from src.models.baselines import SUBSAMPLE_ROWS, Spec, all_specs, build_pipeline  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

RESULTS_CSV = config.TABLES_DIR / "p1_baselines.csv"
MODELS_OUT = config.MODELS_DIR / "baselines"
COLUMNS = ["dataset", "model", "strategy", "subsampled", "threshold", "precision", "recall", "f1",
           "roc_auc", "pr_auc", "train_s", "threshold_rule", "val_pr_auc", "tn", "fp", "fn", "tp",
           "train_rows"]
TOP_K = 5
DISPLAY_NAMES = {"sparkov": "Sparkov", "ulb": "ULB"}


def stratified_subsample(data: XY, n: int) -> XY:
    """Stratified subsample of ``n`` rows (seeded); returns ``data`` unchanged if it is not larger."""
    if len(data.y) <= n:
        return data
    X, _, y, _ = train_test_split(data.X, data.y, train_size=n, stratify=data.y, random_state=config.SEED)
    return XY(X=X, y=y)


def evaluate_spec(dataset: str, spec: Spec, train: XY, val: XY, test: XY):
    """Fit one pipeline; return (result rows, fitted pipeline, val PR-AUC, test scores)."""
    fit_data = stratified_subsample(train, SUBSAMPLE_ROWS) if spec.subsampled else train
    pipe = build_pipeline(spec, fit_data.y)
    start = time.perf_counter()
    pipe.fit(fit_data.X, fit_data.y)
    train_s = time.perf_counter() - start

    val_scores = pipe.predict_proba(val.X)[:, 1]
    test_scores = pipe.predict_proba(test.X)[:, 1]
    val_pr_auc = float(average_precision_score(val.y, val_scores))
    tuned = best_f1_threshold(val.y, val_scores)

    base = {"dataset": dataset, "model": spec.model, "strategy": spec.strategy,
            "subsampled": spec.subsampled, "train_s": round(train_s, 3), "val_pr_auc": val_pr_auc,
            "train_rows": len(fit_data.y)}
    rows = []
    for rule, thr in (("fixed_0.5", DEFAULT_THRESHOLD), ("val_best_f1", tuned)):
        rows.append({**base, **compute_metrics(test.y, test_scores, thr), "threshold_rule": rule})
    logger.info("%s %s/%s: train %.1fs, val PR-AUC %.4f, test PR-AUC %.4f, test F1@0.5 %.4f, "
                "test F1@val-thr(%.4f) %.4f", dataset, spec.model, spec.strategy, train_s, val_pr_auc,
                rows[0]["pr_auc"], rows[0]["f1"], tuned, rows[1]["f1"])
    return rows, pipe, val_pr_auc, test_scores, tuned


def run_dataset(dataset: str, specs: list[Spec], max_train_rows: int | None,
                previous: list[dict], output, save: bool = True) -> list[dict]:
    """Train and evaluate every spec on one dataset; save best model and PR-curve figure."""
    train, val, test = (load_xy(dataset, s) for s in ("train", "val", "test"))
    if max_train_rows:
        train = stratified_subsample(train, max_train_rows)
    logger.info("%s: train %s, val %s, test %s", dataset, train.X.shape, val.X.shape, test.X.shape)

    rows, scores, best = [], {}, None
    for spec in specs:
        spec_rows, pipe, val_pr_auc, test_scores, tuned = evaluate_spec(dataset, spec, train, val, test)
        rows.extend(spec_rows)
        scores[(spec.model, spec.strategy)] = (val_pr_auc, test_scores)
        if best is None or val_pr_auc > best["val_pr_auc"]:
            best = {"spec": spec, "pipe": pipe, "val_pr_auc": val_pr_auc, "threshold": tuned,
                    "test_pr_auc": spec_rows[0]["pr_auc"]}
        pd.DataFrame(previous + rows, columns=COLUMNS).to_csv(output, index=False)
        del pipe

    if not save:
        return rows
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipe"], MODELS_OUT / f"{dataset}_best.joblib", compress=3)
    meta = {"dataset": dataset, "model": best["spec"].model, "strategy": best["spec"].strategy,
            "subsampled": best["spec"].subsampled, "selected_by": "validation PR-AUC",
            "val_pr_auc": best["val_pr_auc"], "test_pr_auc": best["test_pr_auc"],
            "threshold_val_best_f1": best["threshold"], "features": list(FEATURES[dataset]),
            "max_train_rows": max_train_rows}
    (MODELS_OUT / f"{dataset}_best.json").write_text(json.dumps(meta, indent=2))
    logger.info("%s best by val PR-AUC: %s/%s", dataset, best["spec"].model, best["spec"].strategy)

    top = sorted(scores.items(), key=lambda kv: kv[1][0], reverse=True)[:TOP_K]
    curves = [(f"{m} / {s}", test.y, sc) for (m, s), (_v, sc) in top]
    fig = plot_pr_curves(curves, f"{DISPLAY_NAMES[dataset]} test set: top {len(curves)} baselines (ranked by validation PR-AUC)")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"p1_pr_curves_{dataset}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return rows


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the baselines."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["sparkov", "ulb"], choices=["sparkov", "ulb"])
    parser.add_argument("--models", nargs="+", default=None, help="restrict to these model names")
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="stratified cap on train rows (quick checks only; not for reported results)")
    parser.add_argument("--output", default=str(RESULTS_CSV), help="results CSV path")
    parser.add_argument("--no-save", action="store_true", help="skip saving best models and figures")
    args = parser.parse_args(argv)

    setup_logging()
    config.set_seed()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    specs = [s for s in all_specs() if args.models is None or s.model in args.models]
    rows: list[dict] = []
    for dataset in args.datasets:
        rows.extend(run_dataset(dataset, specs, args.max_train_rows, rows, args.output, not args.no_save))
    pd.DataFrame(rows, columns=COLUMNS).to_csv(args.output, index=False)
    logger.info("Wrote %s (%d rows)", args.output, len(rows))


if __name__ == "__main__":
    main()
