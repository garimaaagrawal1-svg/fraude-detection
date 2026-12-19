# Transaction graph (Phase 2)

Code: `src/graph/` (`ids.py`, `build_graph.py`, `stats.py`, `io.py`), entry point `python -m src.run_graph`.
Counts and degrees are in `results/tables/p2_graph_stats.csv`; they are not repeated here.

## Outputs

| File | Content |
|---|---|
| `data/processed/graph_train.pt` | train graph (PyTorch Geometric `HeteroData`, loaded with `src.graph.io.load_graph`) |
| `data/processed/graph_full.pt` | full graph: train, validation and test periods |
| `models/graph/mappings.json` | node id of every entity, how many ids belong to the train graph, feature names, time origin, edge-order checksum, library versions |
| `results/tables/p2_graph_stats.csv` | nodes and edges per type, card degree, edges per split, merchant-cell share |

## Schema

| Node type | Key | Features (`x`) |
|---|---|---|
| `card` | `cc_num` | `age_years`, `is_male`, `log_city_pop`, then five train-period aggregates: `log_train_txn_count`, `train_amt_mean`, `train_amt_std`, `log_train_n_merchants`, `train_night_share` |
| `merchant` | merchant name | `log_train_txn_count`, `train_amt_mean` |
| `location` | 1 x 1 degree lat/long grid cell, for example `36_-82` | `lat_center`, `lon_center` |
| `category` | category name | none (`num_nodes` only; use a learned embedding) |

| Edge type | One edge per | Attributes |
|---|---|---|
| `card -[pays]-> merchant` | transaction | `edge_attr = [log_amt, hour, time_idx]`, `time`, `split` |
| `card -[lives_in]-> location` | card (cell of its home coordinates) | `time` |
| `merchant -[located_at]-> location` | merchant (its most common training-period cell) | `time` |
| `merchant -[in]-> category` | (merchant, category) pair seen | `time` |

Every edge type also has a reverse type named `rev_<relation>` (for example `merchant -[rev_pays]-> card`) with
the same attributes.

- `time_idx` is days since the first training transaction; `time` is the same moment in whole seconds (an `int64`, usable as
  `time_attr` for temporal neighbour sampling); `split` is 0 train, 1 validation, 2 test. A static edge's `time` is when the
  relation first appears.
- Features are raw values with fixed transforms only (`log1p` of counts, age in years): nothing is scaled. Standardise with
  statistics taken from `graph_train.pt` only.
- Edge `i` of `pays` is transaction `i` of train, validation and test concatenated in time order, which is the row order of
  `data/processed/features_*.parquet`. `mappings.json` stores a SHA-256 of the transaction ids in that order for both graphs.

## Train graph and full graph

- **Train graph:** training-period transactions only, with only the entities and static edges that appear in training.
- **Full graph:** adds the validation and test transactions. It is called "full" because validation lies between train and
  test in time. It also adds the cards that first appear after training and their static edges.
- **Same ids:** node ids of training-period entities come first, in sorted order, so the same id means the same entity in both
  graphs and the train graph is a prefix of the full graph. Training embeddings can be applied to the full graph unchanged.
- **Node features stay from training:** in the full graph, the aggregates (transaction counts, amounts, number of merchants,
  night share) are still computed over training transactions only. A card first seen after training has zeros for them, so its
  `log_train_txn_count` is 0. The only values taken from such a card's first transaction are its static attributes (date of
  birth, gender, city population, home cell), which never change. Age is measured at the end of the training period.
- **Merchants and categories:** in Sparkov every merchant and category appears in training, so their features and edges are the
  same in both graphs. If a merchant did appear only later, its cell would come from its own later transactions.
- **Tests:** `tests/test_graph.py` rebuilds the graph after changing every validation and test row and requires the train graph to be
  identical and the training nodes' features in the full graph to be unchanged.

## No labels

Nothing in the graph builder reads `is_fraud`: it is not an input column, and no node, edge or global attribute is a label.
A GNN that predicts transactions must join labels from `features_*.parquet` through the edge order above.

## Limits to keep in mind

- **Aggregates look ahead within the training period.** A card's training-period aggregates include its later training
  transactions. There are no labels in them, but for a training transaction they are not strictly "past only", while for a
  validation or test transaction they are. A GNN trained on `graph_train.pt` sees slightly more than it will see at scoring time.
  Use the `time` attribute for message passing, and consider time-sliced aggregates if this matters.
- **Merchants have no fixed location in Sparkov.** Each transaction has its own merchant coordinates, spread about half a
  degree around the customer. The `located_at` edge is therefore a weak summary: `p2_graph_stats.csv` reports the share of a
  merchant's transactions that fall in its chosen cell (`merchant_location_share`). Linking a merchant to every cell it touches
  would give a nearly complete merchant-cell graph, so one edge per merchant is used.
- **Cards that appear only after training** have no behavioural aggregates, so a model sees them as new.
