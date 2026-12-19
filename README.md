# Sentinel

Sentinel is an adaptive multi-agent explainable framework for credit card fraud detection (M.Tech AI project).
Specialised detector agents, a transaction graph and a fusion layer score each transaction, adapt to concept drift and explain their decisions.
Results are browsed in a Streamlit app hosted on Hugging Face Spaces.

## Setup

Requires Python 3.11 and [Git LFS](https://git-lfs.com) (run `git lfs install` once after cloning).

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The app alone needs only `pip install -r requirements-app.txt`.

**Graph libraries (Phase 2).** `requirements.txt` pins `torch==2.12.1` and `torch-geometric==2.8.1`, and adds the PyTorch
CPU wheel index so a local install gets the small CPU build. These two versions are a pair: torch-geometric 2.8.1 imports
on torch 2.12.1 (tested) but fails on torch 2.16.0 (`torch.jit.script` was removed); torch 2.13 to 2.15 were not tested.

For Google Colab (GPU), install the same pair explicitly, then restart the runtime, because Colab's preinstalled torch may be newer:

```bash
pip install torch==2.12.1 torch-geometric==2.8.1
python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__)"
```

Build the graphs with `python -m src.run_graph` (schema and construction: `docs/graph_definition.md`).

**GNN (Phase 2).** Train the transaction-edge GNN on Google Colab with `notebooks/02_gnn_colab.ipynb` (steps in `docs/gnn_definition.md`).
To test the pipeline locally without a GPU: `python -m src.run_gnn --small` (10% of the cards, CPU, about a minute; its outputs go to the
git-ignored `data/processed/gnn_small/` and are not results).

**Graph agent (Phase 2).** After the GNN is trained: `python -m src.run_graph_agent` builds the graph agent and its comparison with simpler models
(`docs/graph_agent.md`).

**Fusion (Phase 2).** `python -m src.run_fusion` fuses the three agents and sets the risk bands (`docs/fusion.md`).
**Inference (Phase 2).** `python -m src.run_inference` builds the demo sample and measures single-transaction latency and parity (`docs/inference.md`).
**Phase 2 review pack.** `python -m src.run_docs_phase2` writes `docs/phase2_review.md`, `docs/phase2_slides.md` and the number check `docs/phase2_number_check.md`.

**Ablation and comparison (Phase 2).** `python -m src.run_ablation` refits the fusion on every combination of agents, compares the four main models and writes bootstrap intervals (`docs/ablation.md`).

## Data

Put the raw CSVs in `data/raw/` (never committed):

- Sparkov (primary): `fraudTrain.csv`, `fraudTest.csv`
- ULB (reference, IEEE baseline only): `creditcard.csv`

## App

```bash
streamlit run app/app.py     # run from the project root so .streamlit/config.toml is picked up
```

Pages: Overview, Data, Baselines, Agents. The app only reads `results/` and `models/`; regenerate the files it needs with
`python -m src.run_data`, `src.run_eda`, `src.run_baselines`, `src.run_features` and `src.run_agents`.

## Tests

```bash
python -m pytest
```

## Project rules and progress

See [CLAUDE.md](CLAUDE.md) for project rules and [PROGRESS.md](PROGRESS.md) for current status.
