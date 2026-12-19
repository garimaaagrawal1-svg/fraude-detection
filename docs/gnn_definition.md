# GNN on the transaction graph (Phase 2)

Code: `src/graph/gnn.py` (model), `temporal.py` (windows, snapshots, standardisation, sampling), `train_gnn.py` (training, evaluation,
export), `labels.py` (edge labels), entry point `python -m src.run_gnn`, Colab notebook `notebooks/02_gnn_colab.ipynb`.
The graphs it trains on are described in `docs/graph_definition.md`. This page states no results: they are written to
`results/tables/p2_gnn.csv` by the training run (Colab or local; `python -m src.run_gnn`).

## Task

Edge classification: for every transaction (`card -[pays]-> merchant` edge) predict fraud or not.
The head is an MLP on `[card embedding, merchant embedding, edge features]` and returns one logit per transaction.

## Model

- **Inputs:** each node type is projected to 64 dimensions (a `Linear` for types with features, a learned embedding for `category`, which has none).
- **Encoder:** two layers of GraphSAGE, made heterogeneous with `to_hetero` (one copy of each layer per edge type; messages arriving from
  different edge types are averaged). `--model gat` uses multi-head GAT (4 heads, averaged) instead, with a linear skip connection because GAT has no self weight.
- **Edge features for the head:** standardised `log_amt`, and `sin`/`cos` of the hour (so 23:00 and 00:00 are neighbours). The absolute `time_idx`
  is available with `--use-time-index` but is off by default: it grows without bound, so validation and test would lie outside the range seen in training.
- **Loss:** binary cross-entropy with `pos_weight = negatives / positives` of the training edges.
- **Training:** Adam (lr 1e-3, weight decay 1e-5), gradient clipping at 1.0, seed 42. Early stopping on validation PR-AUC (patience 5, at most 30 epochs); the weights of the best epoch are kept.

## Time-respecting message passing

`LinkNeighborLoader` needs the compiled `pyg-lib` or `torch-sparse` packages, which are not available for this setup (locally it raises an
`ImportError`). The graph has about a thousand cards and merchants, so a full-graph encoder pass is cheap, and the model uses time snapshots instead:

- the `pays` edges are cut into windows of 7 days (`--window-days`);
- a transaction in a window is scored from node embeddings computed on the edges with `time` strictly before the window start;
- one gradient step is taken per training window; validation and test windows are scored the same way on the full graph.

A transaction therefore never influences its own embedding and never sees a later edge, in training, validation or test.
`tests/test_gnn.py` scrambles every edge at or after a window's start and requires the window's embeddings to be bit-identical,
and scrambles earlier edges to confirm that the test would notice a change.

Labels are not in the graphs. They are joined by edge order from `data/processed/graph_edge_labels.npz`, which carries the order checksum of
`models/graph/mappings.json`; loading fails if the two do not belong to the same graph build.

## Inputs and standardisation

Node features are standardised with statistics fitted on `graph_train.pt` only and applied to both graphs. `--node-features static` drops the
training-period aggregate columns (see Limits) and keeps only static attributes; a node type left with no column (merchant) gets a constant input.

## Outputs

| File | Content |
|---|---|
| `results/tables/p2_gnn.csv` | validation and test metrics per model and feature mode, at a fixed 0.5 threshold and at the threshold that maximises F1 on validation (applied to test); PR-AUC is the primary metric |
| `models/embeddings/card_emb.npy`, `merchant_emb.npy`, `id_maps.json` | 64-dimensional embeddings (`float32`), one row per id of `id_maps.json`; `_gat` files for the GAT run; `embeddings_info*.json` describes them |
| `models/gnn/gnn_sage.pt`, `gnn_gat.pt` | weights, configuration, standardiser statistics and library versions (`load_checkpoint` rebuilds the model) |

The exported embeddings are **final-snapshot** embeddings: they use every edge up to the end of the data. They describe the nodes now and must not be used
to score earlier transactions. Scoring in time order needs the checkpoint and the snapshots in `train_gnn.py`.

`python -m src.run_gnn --small` samples 10% of the cards (with their whole histories) and trains for a few epochs on CPU. It tests the pipeline and writes
under `data/processed/gnn_small/` (git-ignored), never to `models/` or `results/tables/`; its numbers are not results.
`--output-dir DIR` redirects any run.

## Running on Colab

1. Locally: `python -m src.run_graph`, then `python -m src.run_gnn --prepare-inputs` (writes `data/processed/gnn_colab_inputs.zip`).
2. Push the code to GitHub, upload the zip to `My Drive/sentinel/`, open `notebooks/02_gnn_colab.ipynb` in Colab with a GPU runtime and run all cells.
3. Download `sentinel_gnn_outputs.zip` and unzip it in the project root.

The notebook installs the pinned `torch` and `torch-geometric` (the same versions as `requirements.txt`; a test checks this).

## Limits

- **Training-period aggregates look ahead.** The card and merchant aggregates in the node features cover the whole training period, so for a training transaction
  they include that card's later (and the transaction's own) training activity. They contain no labels, but they carry card-level information about training-period
  fraud (for example higher amounts and night share) that is not strictly "past only". Validation and test use the same training-period values, which are past for them.
  A model can lean on these columns in training more than it can afterwards; validation PR-AUC (computed with past-only values) shows it, and `--node-features static`
  gives the version without them for comparison.
- **Embeddings:** see above (final snapshot only).
- **GAT cost:** one full-size GAT pass is slow on CPU (tens of seconds); use a GPU.
- **Reproducibility:** seeds are fixed, but GPU scatter operations and multi-threaded CPU reductions are not bit-reproducible, so repeated runs agree to about the fourth decimal of a metric, not exactly.
- **One configuration:** default hyperparameters, one seed, no confidence intervals yet.
