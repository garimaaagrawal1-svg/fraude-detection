# Sentinel progress

## Current phase
P1 Foundation (0-25%): data loading and time-based split done.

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

### Step 1: Sparkov loading and time-based split (2026-11-24)
- `src/data/load.py`: `load_sparkov()` / `clean_sparkov()`. Drops PII (first, last, street), the CSV index column and `unix_time` (offset by years from `trans_date_trans_time` in the source, e.g. 1325376018 = 2012 for a 2019 row). Parses `trans_time` and `dob`, keeps `cc_num`, `trans_num`, `zip` as strings, strips the synthetic `fraud_` merchant prefix, sorts by (trans_time, trans_num).
- `src/data/split.py`: `time_split()` keeps fraudTest as test, and splits fraudTrain at the point where the last 15% of its time span begins (val). Refuses overlapping periods. `split_summary()` gives per-split counts.
- `src/run_split.py` (`python -m src.run_split`): writes `data/processed/{train,val,test}.parquet` and `results/tables/split_summary.csv`.
- `src/utils/logging.py`: `setup_logging()`.
- `tests/test_data_split.py`: 8 tests (PII removal, sorting and types, chronological disjoint split, 15%-of-period cutoff, overlap rejection, bad fraction, summary counts, real Parquet outputs). Full suite: 23 passed.

Files changed: src/data/load.py, src/data/split.py, src/run_split.py, src/utils/__init__.py, src/utils/logging.py, tests/test_data_split.py, results/tables/split_summary.csv, PROGRESS.md.

## Metrics so far
No model metrics yet. Data split (from `results/tables/split_summary.csv`): train 1,099,023 rows / 6,350 fraud; val 197,652 / 1,156; test 555,719 / 2,145. Validation cutoff 2020-04-01 21:11:37. The test fraud rate is lower than train and val, which matters for threshold transfer.

## Open issues
- `dataset/fraudTest.csv` was locked by another program, so it was copied (not moved) to `data/raw/`. Once it is closed, delete the leftover `dataset/` folder (git-ignored).
- To run Python 3.11 outside the venv, uv installed it in `C:\Users\admin\.local\bin`, which is not on PATH. Collaborators need their own Python 3.11 install (see README).

## Next step
Step 2 (P1): behavioural and temporal features (`src/features`). Per card, using only past transactions: time since the card's previous transaction, rolling counts and amount statistics over 1h/24h/7d windows, amount relative to the card's history; plus hour/weekday, age at transaction, customer-merchant distance. Tests must prove no look-ahead (a feature at time t never changes when later rows are added). Output: feature Parquet per split.
