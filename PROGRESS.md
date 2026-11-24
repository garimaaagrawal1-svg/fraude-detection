# Sentinel progress

## Current phase
P1 Foundation (0-25%): repository bootstrapped.

## Steps done

### Step 0: Repository bootstrap (2026-11-24)
- Folder layout from CLAUDE.md, with a README.md in each top-level folder; `src/` subpackages have `__init__.py`.
- `.venv` on Python 3.11.18 (installed with uv, because the machine only has Python 3.14 system-wide).
- Pinned `requirements.txt` (13 packages) and `requirements-app.txt` (8 packages). Pins are the versions that installed and resolved together in `.venv`.
- `.gitignore` (.venv, __pycache__, data/raw, data/processed, .ipynb_checkpoints, .env, plus all `*.csv` except `results/tables/`).
- `.gitattributes`: Git LFS for models/**/*.{pkl,joblib,npy,json,pt}; LFS hooks installed locally.
- `src/config.py`: project paths, `SEED = 42`, `set_seed()`.
- `tests/test_smoke.py`: 15 tests (seed value, 13 project directories exist, seeding is reproducible). Result: 15 passed.
- Raw data placed in `data/raw/` (fraudTrain.csv, fraudTest.csv, creditcard.csv).

Files changed: CLAUDE.md, README.md, PROGRESS.md, requirements.txt, requirements-app.txt, .gitignore, .gitattributes, src/config.py, src/__init__.py, src/*/__init__.py, tests/__init__.py, tests/test_smoke.py, {data,notebooks,src,app,models,results,tests,scripts,docs}/README.md, .gitkeep markers.

## Metrics so far
None. No model has been trained yet.

## Open issues
- `dataset/fraudTest.csv` was locked by another program, so it was copied (not moved) to `data/raw/`. Once it is closed, delete the leftover `dataset/` folder (git-ignored).
- To run Python 3.11 outside the venv, uv installed it in `C:\Users\admin\.local\bin`, which is not on PATH. Collaborators need their own Python 3.11 install (see README).

## Next step
Step 1 (P1): data loading and time-based split for Sparkov. Load raw CSVs, drop PII (first, last, street), parse timestamps, build the train / validation (last 15% of the training period) / test split without shuffling, save to `data/processed/` as Parquet, with tests that check time ordering and no overlap between splits.
