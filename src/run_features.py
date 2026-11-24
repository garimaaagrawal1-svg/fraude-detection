"""Feature engineering step: build engineered features and compare XGBoost with and without them.

Usage: python -m src.run_features [--skip-build]

Writes data/processed/features_{train,val,test}.parquet, results/tables/p1_features.csv,
results/tables/p1_feature_importance.csv, results/tables/p1_unseen_cards.csv and
results/figures/p1_feature_importance_gain.png. Sparkov only (ULB has no card or merchant ids).
The XGBoost setup (class weights, validation-chosen threshold) is identical to the P1 baseline.
"""

from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.metrics import compute_metrics  # noqa: E402
from src.evaluation.plots import plot_feature_importance  # noqa: E402
from src.features.basic import SPARKOV_BASIC, XY  # noqa: E402
from src.features.build import ALL_FEATURES, ENGINEERED_FEATURES, SPLITS, build_all, features_path  # noqa: E402
from src.models.baselines import Spec  # noqa: E402
from src.run_baselines import evaluate_spec  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

FEATURES_CSV = config.TABLES_DIR / "p1_features.csv"
IMPORTANCE_CSV = config.TABLES_DIR / "p1_feature_importance.csv"
UNSEEN_CSV = config.TABLES_DIR / "p1_unseen_cards.csv"
IMPORTANCE_PNG = config.FIGURES_DIR / "p1_feature_importance_gain.png"
BASELINE_CSV = config.TABLES_DIR / "p1_baselines.csv"

MATURE_MIN_HISTORY = 100
ALL_ROWS = "all test rows"
MATURE_ROWS = f"test rows, card has >= {MATURE_MIN_HISTORY} earlier transactions"
COLUMNS = ["dataset", "model", "strategy", "feature_set", "n_features", "eval_rows", "subsampled",
           "threshold_rule", "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_s",
           "val_pr_auc", "tn", "fp", "fn", "tp", "train_rows"]
SPEC = Spec("xgboost", "class_weight")


def to_xy(df: pd.DataFrame, columns) -> XY:
    """Feature matrix (NaN kept: XGBoost handles missing values) and labels."""
    return XY(X=df[list(columns)].to_numpy("float64"), y=df["is_fraud"].to_numpy("int8"))


def unseen_card_table(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Validation/test rows whose card never appears in train: counts and fraud rates."""
    train_cards = set(data["train"]["cc_num"])
    rows = []
    for split in ("val", "test"):
        d = data[split]
        unseen = ~d["cc_num"].isin(train_cards)
        rows.append({
            "split": split,
            "rows": len(d),
            "rows_on_unseen_cards": int(unseen.sum()),
            "unseen_cards": int(d.loc[unseen, "cc_num"].nunique()),
            "fraud_rows_on_unseen_cards": int(d.loc[unseen, "is_fraud"].sum()),
            "fraud_rate_unseen_cards": float(d.loc[unseen, "is_fraud"].mean()) if unseen.any() else float("nan"),
            "fraud_rate_seen_cards": float(d.loc[~unseen, "is_fraud"].mean()),
        })
    return pd.DataFrame(rows)


def importance_table(pipe, columns) -> pd.DataFrame:
    """Gain-based importance of the XGBoost step, one row per feature (0 for unused features)."""
    booster = pipe.named_steps["clf"].get_booster()
    names = {f"f{i}": c for i, c in enumerate(columns)}
    gain = {names[k]: v for k, v in booster.get_score(importance_type="gain").items()}
    total = {names[k]: v for k, v in booster.get_score(importance_type="total_gain").items()}
    out = pd.DataFrame({"feature": list(columns)})
    out["group"] = ["engineered" if c in ENGINEERED_FEATURES else "basic" for c in columns]
    out["gain"] = out["feature"].map(gain).fillna(0.0)
    out["total_gain"] = out["feature"].map(total).fillna(0.0)
    out["gain_share"] = out["gain"] / out["gain"].sum()
    out["total_gain_share"] = out["total_gain"] / out["total_gain"].sum()
    return out.sort_values("gain", ascending=False).reset_index(drop=True)


def compare(data: dict[str, pd.DataFrame]):
    """Train XGBoost (class weights) on basic and on basic+engineered features; return rows and last pipeline."""
    mature = (data["test"]["card_txn_count"] >= MATURE_MIN_HISTORY).to_numpy()
    logger.info("Mature-card test rows: %d of %d (%d fraud)", mature.sum(), len(mature),
                int(data["test"]["is_fraud"].to_numpy()[mature].sum()))
    rows, pipe = [], None
    for name, cols in (("basic", SPARKOV_BASIC), ("basic+engineered", ALL_FEATURES)):
        train, val, test = (to_xy(data[s], cols) for s in SPLITS)
        spec_rows, pipe, _val_pr, scores, tuned = evaluate_spec("sparkov", SPEC, train, val, test)
        for r in spec_rows:
            rows.append({**r, "feature_set": name, "n_features": len(cols), "eval_rows": ALL_ROWS})
        for rule, thr in (("fixed_0.5", 0.5), ("val_best_f1", tuned)):
            m = compute_metrics(test.y[mature], scores[mature], thr)
            rows.append({**spec_rows[0], **m, "threshold_rule": rule, "feature_set": name,
                         "n_features": len(cols), "eval_rows": MATURE_ROWS})
    return pd.DataFrame(rows)[COLUMNS], pipe


def check_against_baseline(table: pd.DataFrame) -> None:
    """Log whether the 'basic' rows reproduce the P1 baseline XGBoost (class_weight) numbers."""
    if not BASELINE_CSV.exists():
        return
    base = pd.read_csv(BASELINE_CSV)
    base = base[(base.dataset == "sparkov") & (base.model == "xgboost") & (base.strategy == "class_weight")]
    mine = table[(table.feature_set == "basic") & (table.eval_rows == ALL_ROWS)]
    for rule in ("fixed_0.5", "val_best_f1"):
        a = float(base[base.threshold_rule == rule]["pr_auc"].iloc[0])
        b = float(mine[mine.threshold_rule == rule]["pr_auc"].iloc[0])
        logger.info("Baseline check (%s): p1_baselines PR-AUC %.6f vs re-run %.6f (diff %.2e)", rule, a, b, abs(a - b))


def main(argv: list[str] | None = None) -> None:
    """Build features, compare models, write tables and the importance figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-build", action="store_true", help="reuse existing features_*.parquet")
    args = parser.parse_args(argv)

    setup_logging()
    config.set_seed()
    if not args.skip_build:
        build_all()
    data = {s: pd.read_parquet(features_path(s)) for s in SPLITS}

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    unseen_card_table(data).to_csv(UNSEEN_CSV, index=False)

    table, pipe = compare(data)
    table.to_csv(FEATURES_CSV, index=False)
    check_against_baseline(table)

    imp = importance_table(pipe, ALL_FEATURES)
    imp.to_csv(IMPORTANCE_CSV, index=False)
    fig = plot_feature_importance(imp)
    fig.savefig(IMPORTANCE_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s, %s, %s, %s", FEATURES_CSV.name, IMPORTANCE_CSV.name, UNSEEN_CSV.name, IMPORTANCE_PNG.name)


if __name__ == "__main__":
    main()
