# Inference pipeline

`src/inference/pipeline.py` scores one transaction at a time from saved artifacts. Entry point: `python -m src.run_inference`.

## Use
```python
from src.inference.pipeline import SentinelPipeline
pipe = SentinelPipeline.load()
out = pipe.score(tx, history)   # history: the card's earlier rows; None uses the history store
# out = {probability, band, agent_scores, features_used}
```

## Design
- **Same code as offline.** The new row is appended to the card's history and `compute_features` (the offline function) runs on that frame, so online and offline features agree by construction. Rows at or after the transaction time are never used.
- **History store** (`history.py`): `recent(card, before)` returns strictly earlier rows. An explicit `history` argument is filtered to the same card and earlier times.
- **Merchant table** (`merchant_stats.py`): merchant degree over time and the frozen training fraud share. The share is served only for times after the training period and never reads labels outside training. The table is a snapshot; it is not updated online.
- **Embeddings** come from `EmbeddingLookup` (`src/graph/lookup.py`, numpy only). New cards or merchants get a zero vector and an "unseen" flag.
- **No torch.** Nothing under `src/inference` imports torch or torch_geometric (checked by tests, including a fresh-process test).
- **Single-row speed**: XGBoost and Isolation Forest run with `n_jobs=1`.

## Results (from `results/tables/p2_inference_*.csv`)
- Parity with the offline fused score on the 200 demo rows: largest difference 2.2e-16 in probability; 45 quantities compared, largest difference 2.8e-8 (rounding in one offline cumulative sum).
- Latency: see `p2_inference_latency.csv` (row `all`); the budget is 1 s per transaction.
- Truncating the history changes scores a lot (same CSV, other rows): features such as counts and running means need the full history.

## Limits
- Exact parity needs the card's complete history. A production store must keep it, or keep sufficient statistics.
- The merchant table is a snapshot of the training/validation/test data.
- Demo `cc_num` values are synthetic.
