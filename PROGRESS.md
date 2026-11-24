# Sentinel progress

## Current phase
P1 Foundation (0-25%): data pipeline done (Sparkov + ULB loaded, preprocessed, split, saved).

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

### Step 1: Sparkov loading and time-based split (2026-11-24) [superseded by step 2]
- `src/data/load.py`: `load_sparkov()` / `clean_sparkov()`. Drops PII (first, last, street), the CSV index column and `unix_time` (offset by years from `trans_date_trans_time` in the source, e.g. 1325376018 = 2012 for a 2019 row). Parses `trans_time` and `dob`, keeps `cc_num`, `trans_num`, `zip` as strings, strips the synthetic `fraud_` merchant prefix, sorts by (trans_time, trans_num).
- `src/data/split.py`: `time_split()` keeps fraudTest as test, and splits fraudTrain at the point where the last 15% of its time span begins (val). Refuses overlapping periods. `split_summary()` gives per-split counts.
- `src/run_split.py` (`python -m src.run_split`): writes `data/processed/{train,val,test}.parquet` and `results/tables/split_summary.csv`.
- `src/utils/logging.py`: `setup_logging()`.
- `tests/test_data_split.py`: 8 tests (PII removal, sorting and types, chronological disjoint split, 15%-of-period cutoff, overlap rejection, bad fraction, summary counts, real Parquet outputs). Full suite: 23 passed.

Files changed: src/data/load.py, src/data/split.py, src/run_split.py, src/utils/__init__.py, src/utils/logging.py, tests/test_data_split.py, results/tables/split_summary.csv, PROGRESS.md.

### Step 2: Data pipeline, Sparkov + ULB (2026-11-24)
Replaces step 1's `run_split` (removed with its tests and `split_summary.csv`).
- `src/data/load.py`: `load_sparkov()` and `load_ulb()` with explicit dtype maps. Sparkov: parses `trans_time` and `dob`, sorts by (trans_time, trans_num). ULB: adds `row_id` (original row number), sorts by Time, and logs the count of exact duplicate rows.
- `src/data/preprocess.py`: drops first, last, street and `unix_time`. Keeps `cc_num`, `merchant` (`fraud_` prefix stripped) and `trans_num` as id columns, and keeps raw `category`. Derives hour, day_of_week, month, age (years at transaction time), log_amt (log1p), distance_km (haversine), is_male. Fit on train only: one-hot `cat_*` encoder (14 categories, unseen gives all zeros), StandardScaler over amt, city_pop and the 6 derived numerics (output in `*_scaled` columns). ULB: StandardScaler on Time and Amount only (V1-V28 are already PCA).
- `src/data/split.py`: Sparkov time split (val = last 15% of the fraudTrain time span, test = fraudTest, refuses overlap). ULB stratified 70/15/15 with seed 42.
- `src/run_data.py` (`python -m src.run_data`): writes `data/processed/{sparkov,ulb}_{train,val,test}.parquet`, `models/preprocess/{sparkov_category_encoder,sparkov_scaler,ulb_scaler}.joblib` (Git LFS) and `results/tables/data_summary.csv`, and prints the summary.
- Tests: `tests/test_data_pipeline.py` (7 unit tests on synthetic data) and `tests/test_no_leakage.py` (7 tests on real outputs: time order, no trans_num or row_id in two splits, no PII, scaler mean/var and sample count equal train-only stats, encoder categories equal train categories). Full suite: 29 passed, no warnings.

Files changed: src/data/load.py, src/data/preprocess.py (new), src/data/split.py, src/run_data.py (new), src/run_split.py (deleted), tests/test_data_pipeline.py (new), tests/test_no_leakage.py (new), tests/test_data_split.py (deleted), results/tables/data_summary.csv (new), results/tables/split_summary.csv (deleted), models/preprocess/*.joblib (new), PROGRESS.md.

## Metrics so far
No model metrics yet. Data summary in `results/tables/data_summary.csv` (rows, fraud, fraud rate, time range per split):
- Sparkov: train 1,099,023 / 6,350 fraud; val 197,652 / 1,156; test 555,719 / 2,145. The test fraud rate (0.386%) is below train (0.578%) and val (0.585%).
- ULB: train 199,364 / 344; val 42,721 / 74; test 42,722 / 74.

## Open issues
- ULB contains exact duplicate rows (count logged by `load_ulb`). The stratified split can place copies of the same row in train and test, which flatters ULB scores. They are kept to match the IEEE baseline; consider a deduplicated variant when reporting.
- Sparkov's lower test fraud rate means a validation-chosen threshold may transfer imperfectly.
- `dataset/fraudTest.csv` was locked by another program, so it was copied (not moved) to `data/raw/`. Once it is closed, delete the leftover `dataset/` folder (git-ignored).
- To run Python 3.11 outside the venv, uv installed it in `C:\Users\admin\.local\bin`, which is not on PATH. Collaborators need their own Python 3.11 install (see README).

## Next step
Step 3 (P1): behavioural and temporal card features (`src/features`). Per card, using only past transactions: time since the card's previous transaction, rolling counts and amount stats over 1h/24h/7d, amount relative to the card's history, new-merchant flag. Train/val/test are computed in one chronological pass so val/test rows see earlier history but never later rows. Tests must prove no look-ahead (features at time t do not change when later rows are added).
