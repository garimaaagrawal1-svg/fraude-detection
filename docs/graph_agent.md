# Graph agent (Phase 2)

Code: `src/features/graph_features.py` (handcrafted features), `src/graph/embeddings.py` (time-window embeddings and lookup),
`src/agents/graph_agent.py` (the agent), entry point `python -m src.run_graph_agent`. It needs the GNN trained by
`python -m src.run_gnn` (see `docs/gnn_definition.md`). This page states no results: they are in `results/tables/p2_graph_agent.csv`.

## What the agent sees

For every transaction, in this order:

1. the 38 tabular features (21 basic and 17 engineered), the same set as the Phase 1 XGBoost comparison;
2. three handcrafted graph features (below);
3. the card embedding and the merchant embedding (64 dimensions each) and two flags, `card_unseen` and `merchant_unseen`.

The model is the class-weighted XGBoost of the other agents, with isotonic calibration on validation (`XGBRiskAgent`).

### Handcrafted graph features

Each is "as of the transaction": it uses only transactions strictly before its time.

| Feature | Definition |
|---|---|
| `card_degree` | distinct merchants the card has paid before (neighbours in the transaction graph); no labels |
| `merchant_degree` | distinct cards that have paid the merchant before; no labels |
| `merchant_fraud_share` | fraction of the merchant's earlier **training** transactions that were fraud; NaN while fewer than 20 are available |

Only training labels are ever read. For a training row the share covers the training rows before it, so neither its own label nor
any later label is in its feature. For a validation or test row every training row is earlier, so it is the merchant's share over the
whole training period. (A share computed over all training rows and then given to training rows would contain each row's own label.)

### Embeddings, in time order

The final embeddings written by `run_gnn` use every edge up to the end of the data, so they would leak the future and the transaction's own edge.
Instead `export_window_embeddings` applies the trained GNN once per 7-day window: for each window it stores the embeddings of all cards and merchants
computed from the edges strictly before the window starts (`models/embeddings/card_emb_by_window.npy`, `merchant_emb_by_window.npy`, shape
`[window, node, 64]`). A transaction uses the latest window starting at or before its time, never a later one; this is the same rule the GNN is scored with.
The arrays are derived from the checkpoint and are regenerated when the checkpoint changes.

**Unknown ids.** A card or merchant that is not in the *train graph* (never seen in training, or missing from the id maps) gets a zero vector
and its `unseen` flag set. In Sparkov this affects the cards that first appear after training. The agent never trains on a flag value of 1,
because every card is seen during training.

## The comparison

| Variant | Model |
|---|---|
| a | XGBoost on the tabular features only |
| b | the GNN alone (time-snapshot scores, no XGBoost) |
| c | XGBoost on tabular + the three graph features |
| d | XGBoost on tabular + graph features + embeddings + flags: **the graph agent** |

a, c and d use the same XGBoost settings, so the differences come from the inputs. Metrics are computed on raw scores (rank-based, so the isotonic step
cannot blur ties), with the threshold chosen on validation and applied to test, on all test rows and on rows whose card has at least 100 earlier
transactions. `graph_risk` in `agent_scores_{val,test}.parquet` is the calibrated score of d; `p2_graph_agent_importance.csv` gives the share of gain per input group.

## Limits

- **The GNN has seen the training labels.** Its weights were fitted on the training transactions, so embedding features of training rows are
  not out-of-sample (a stacking leak). The agent can therefore trust the embeddings more than it should. Validation and test rows use only
  information from before their own time, so the comparison on them is honest, and it shows whether the embeddings help out of sample.
  Cross-fitting the GNN would remove the leak; it was not done.
- **Not a pure graph view.** The agent also sees all tabular features, as requested, so it overlaps with the behaviour and temporal agents.
- **Degrees saturate.** Distinct-neighbour counts stop changing once a card or merchant has met most of its neighbours.
- **Calibration.** `graph_risk` is calibrated on all of validation like the other agents; the fusion step must recalibrate every agent on the earlier
  half of validation (CLAUDE.md).
- `run_agents` rewrites the agent score files without `graph_risk`; run `run_graph_agent` again afterwards.
