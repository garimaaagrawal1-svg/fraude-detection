"""Build the inference artifacts, check the pipeline against the offline scores, and measure its latency.

Usage: python -m src.run_inference [--rebuild]

1. Builds ``models/inference/merchant_stats.joblib`` and ``data/samples/demo_transactions.parquet`` if they are missing (or with ``--rebuild``).
2. Scores the 200 demo transactions one at a time with ``SentinelPipeline`` and its history store, and compares every model input,
   the agent risks and the fused probability with the offline values (``features_test``, ``graph_features_test``, ``fused_test``).
3. Measures the time per transaction on this machine (history lookup, features, three agents, fusion, band), and repeats the run with
   the history cut to the latest K rows to show how much the scores move when the store keeps less.

Writes results/tables/p2_inference_parity.csv and p2_inference_latency.csv and prints the average latency.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config
from src.features.graph_features import GRAPH_FEATURES
from src.inference.demo import DEMO_PATH, build_demo_sample, load_demo, transaction_dict
from src.inference.history import HistoryStore
from src.inference.merchant_stats import DEFAULT_PATH as MERCHANT_STATS_PATH
from src.inference.merchant_stats import build_merchant_stats
from src.inference.pipeline import MODEL_INPUTS, SentinelPipeline
from src.fusion.stacking import AGENTS
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

PARITY_CSV = config.TABLES_DIR / "p2_inference_parity.csv"
LATENCY_CSV = config.TABLES_DIR / "p2_inference_latency.csv"
HISTORY_LIMITS: tuple[int | None, ...] = (None, 500, 250, 100, 50, 10)
LATENCY_BUDGET_S = 1.0


def offline_reference(trans_nums: pd.Series) -> dict[str, pd.DataFrame]:
    """Offline model inputs, agent risks and fused scores of the given test transactions, indexed by ``trans_num``."""
    feats = pd.read_parquet(config.PROCESSED_DIR / "features_test.parquet")
    graph = pd.read_parquet(config.PROCESSED_DIR / "graph_features_test.parquet")
    fused = pd.read_parquet(config.PROCESSED_DIR / "fused_test.parquet")
    inputs = feats.set_index("trans_num").join(graph.set_index("trans_num")[list(GRAPH_FEATURES)])[list(MODEL_INPUTS)]
    return {"inputs": inputs.loc[trans_nums], "fused": fused.set_index("trans_num").loc[trans_nums]}


def run_setting(pipeline: SentinelPipeline, demo_rows: pd.DataFrame, limit: int | None) -> tuple[list[dict], np.ndarray]:
    """Score every demo row once with the history cut to ``limit`` rows; returns the results and the seconds per call."""
    pipeline.max_history_rows = limit
    results, seconds = [], []
    for _, row in demo_rows.iterrows():
        tx = transaction_dict(row)
        start = time.perf_counter()
        results.append(pipeline.score(tx))
        seconds.append(time.perf_counter() - start)
    return results, np.array(seconds)


def parity_table(results: list[dict], reference: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Largest difference between the online and the offline value of every model input, agent risk and the fused probability."""
    rows = []
    for name in MODEL_INPUTS:
        online = np.array([np.nan if r["features_used"][name] is None else r["features_used"][name] for r in results], dtype="float64")
        offline = reference["inputs"][name].to_numpy("float64")
        diff = np.abs(online - offline)
        rows.append({"quantity": name, "kind": "model input", "rows": len(online), "max_abs_diff": float(np.nanmax(diff)) if (~np.isnan(diff)).any() else 0.0,
                     "nan_mismatches": int((np.isnan(online) != np.isnan(offline)).sum())})
    for agent in AGENTS:
        online = np.array([r["agent_scores"][agent] for r in results])
        offline = reference["fused"][f"{agent}_risk_recal"].to_numpy()
        rows.append({"quantity": f"{agent} risk", "kind": "agent risk", "rows": len(online), "max_abs_diff": float(np.abs(online - offline).max()), "nan_mismatches": 0})
    online = np.array([r["probability"] for r in results])
    rows.append({"quantity": "fused probability", "kind": "probability", "rows": len(online),
                 "max_abs_diff": float(np.abs(online - reference["fused"]["final_risk"].to_numpy()).max()), "nan_mismatches": 0})
    return pd.DataFrame(rows)


def main() -> None:
    """Build artifacts if needed, check parity and measure latency."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="rebuild the merchant table and the demo sample")
    args = parser.parse_args()
    setup_logging()
    config.set_seed()
    if args.rebuild or not MERCHANT_STATS_PATH.exists():
        build_merchant_stats()
    if args.rebuild or not DEMO_PATH.exists():
        build_demo_sample()

    demo = load_demo()
    store = HistoryStore(demo)
    demo_rows = demo[demo["is_demo"]].reset_index(drop=True)
    start = time.perf_counter()
    pipeline = SentinelPipeline.load(history_store=store)
    load_seconds = time.perf_counter() - start
    reference = offline_reference(demo_rows["trans_num"])
    y = demo_rows["is_fraud"].to_numpy()
    offline_prob = reference["fused"]["final_risk"].to_numpy()
    offline_band = reference["fused"]["risk_band"].to_numpy()

    rows, parity = [], None
    for limit in HISTORY_LIMITS:
        results, seconds = run_setting(pipeline, demo_rows, limit)
        prob = np.array([r["probability"] for r in results])
        warm = seconds[1:]  # the first call after loading is reported separately
        rows.append({"history_rows_limit": "all" if limit is None else limit, "n_transactions": len(seconds),
                     "mean_history_rows": float(np.mean([min(limit or 10**9, int(demo.loc[(demo["cc_num"] == t["cc_num"]) & (demo["trans_time"] < t["trans_time"])].shape[0]))
                                                          for t in (transaction_dict(r) for _, r in demo_rows.iterrows())])),
                     "mean_ms": 1000 * warm.mean(), "median_ms": 1000 * np.median(warm), "p95_ms": 1000 * np.percentile(warm, 95), "max_ms": 1000 * warm.max(),
                     "first_call_ms": 1000 * seconds[0] if limit is None else np.nan,
                     "mean_abs_prob_diff": float(np.abs(prob - offline_prob).mean()), "max_abs_prob_diff": float(np.abs(prob - offline_prob).max()),
                     "bands_changed": int((np.array([r["band"] for r in results]) != offline_band).sum()), "roc_auc_demo": float(roc_auc_score(y, prob))})
        if limit is None:
            parity = parity_table(results, reference)
    pipeline.max_history_rows = None

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    parity.to_csv(PARITY_CSV, index=False)
    latency = pd.DataFrame(rows)
    latency.to_csv(LATENCY_CSV, index=False)
    full = latency.iloc[0]
    print(f"pipeline loaded in {load_seconds:.2f} s; first transaction {full.first_call_ms:.0f} ms")
    print(f"AVERAGE LATENCY per transaction with the full history: {full.mean_ms:.1f} ms "
          f"(median {full.median_ms:.1f}, 95th percentile {full.p95_ms:.1f}, max {full.max_ms:.1f}; budget {1000 * LATENCY_BUDGET_S:.0f} ms)")
    print(f"largest difference to the offline fused probability over {full.n_transactions} transactions: {full.max_abs_prob_diff:.2e}")
    print(latency[["history_rows_limit", "mean_history_rows", "mean_ms", "max_ms", "mean_abs_prob_diff", "max_abs_prob_diff", "bands_changed", "roc_auc_demo"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
