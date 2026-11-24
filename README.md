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
