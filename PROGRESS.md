# Sentinel progress

## Current phase
P1 Foundation (0-25%): data pipeline, EDA and baseline models done.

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

### Step 3: EDA on the Sparkov train split (2026-11-24)
- `src/evaluation/eda.py`: one table function and one plot function per figure. Shared style: 150 dpi, reference palette (genuine #2a78d6, fraud #eb6834), recessive grid, labelled axes. Each figure was viewed after rendering and fixed where labels collided.
- `src/run_eda.py` (`python -m src.run_eda`): writes 10 tables `results/tables/eda_*.csv` and 7 figures `results/figures/eda/0[1-7]_*.png`.
- `notebooks/01_eda.ipynb`: executed. Each section prints its numbers, shows the figure, saves the PNG and gives a 1-2 sentence observation citing only printed numbers.
- `docs/eda_notes.md`: top 5 findings for feature engineering (bursts/velocity, amount vs card history, night hours, card-history length (with simulator caveat), category x amount) plus two low-value signals (distance, calendar trend).
- `tests/test_eda.py`: 8 tests on hand-built frames (class counts, hourly and category rates, card groups, history position uses time order, burst span, weekly flag, 7 figures). Full suite: 37 passed.
- Added ipykernel, nbformat and nbclient to requirements.txt (notebook execution).

Files changed: src/evaluation/eda.py (new), src/run_eda.py (new), notebooks/01_eda.ipynb (new), docs/eda_notes.md (new), tests/test_eda.py (new), results/tables/eda_*.csv (10 new), results/figures/eda/*.png (7 new), requirements.txt, PROGRESS.md.

### Step 4: Baseline models (2026-11-24)
- `src/models/baselines.py`: 6 classifiers (logreg, knn, svm, decision_tree, random_forest, xgboost) x 4 imbalance strategies (none, smote, undersample, class_weight; scale_pos_weight for XGBoost) as imblearn Pipelines `StandardScaler -> [sampler] -> classifier`, plus a soft-voting ensemble (LR + DT + RF + XGB) with random undersampling. 24 specs per dataset (KNN has no class-weight option). Resampling happens only inside `fit`, so val and test are never resampled.
- KNN and SVM train on a stratified 100,000-row subsample (`subsampled=True`, 28 result rows).
- `src/evaluation/metrics.py`: precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion counts; `best_f1_threshold` on validation. `src/evaluation/plots.py`: PR-curve figure.
- `src/features/basic.py`: basic features only (amount, hour, day_of_week, age, is_male, distance_km, city_pop, 14 category one-hots = 21 for Sparkov; Time, V1-V28, Amount = 30 for ULB).
- `src/run_baselines.py` (`python -m src.run_baselines`): writes `results/tables/p1_baselines.csv` (96 rows = 2 datasets x 24 specs x 2 threshold rules: `fixed_0.5` and `val_best_f1`; columns are the requested ones plus threshold_rule, val_pr_auc, tn/fp/fn/tp, train_rows), `results/figures/p1_pr_curves_{sparkov,ulb}.png` (top 5 by validation PR-AUC), and the best model per dataset (chosen by validation PR-AUC) in `models/baselines/` (Git LFS, 13 MB and 4 MB).
- `tests/test_metrics.py` (4 tests, hand-worked example) and `tests/test_baselines.py` (7 tests). Full suite: 48 passed.
- Reproducibility: a second fit of random forest and XGBoost gave identical metrics (max difference 0.0 over 32 rows).

Files changed: src/models/{__init__,baselines}.py, src/evaluation/{metrics,plots}.py, src/features/basic.py, src/run_baselines.py, tests/test_{metrics,baselines}.py, results/tables/p1_baselines.csv, results/figures/p1_pr_curves_*.png, models/baselines/*, PROGRESS.md.

## Metrics so far
No model metrics yet. Data summary in `results/tables/data_summary.csv` (rows, fraud, fraud rate, time range per split):
- Sparkov: train 1,099,023 / 6,350 fraud; val 197,652 / 1,156; test 555,719 / 2,145. The test fraud rate (0.386%) is below train (0.578%) and val (0.585%).
- ULB: train 199,364 / 344; val 42,721 / 74; test 42,722 / 74.
- EDA (train split, `results/tables/eda_*.csv`): hours 22-03 hold 84.7% of fraud from 23.5% of transactions; 75.9% of fraud is $200-1,500; fraud rate 6.45% in a card's first 5 transactions vs 0.48% after 100; 60 of 968 cards are fraud-only.
- Baselines (`results/tables/p1_baselines.csv`, test set, threshold = best F1 on validation, model chosen by validation PR-AUC):
  - Sparkov best: random_forest / class_weight, PR-AUC 0.8804, precision 0.9118, recall 0.7860, F1 0.8443, ROC-AUC 0.9881 (validation PR-AUC 0.9225). Next: xgboost/smote 0.8770, random_forest/none 0.8720, xgboost/class_weight 0.8690.
  - ULB best: random_forest / smote, PR-AUC 0.8354, precision 0.8769, recall 0.7703, F1 0.8201, ROC-AUC 0.9577. Next: xgboost/smote 0.8338, xgboost/class_weight 0.8300.
  - Soft-voting + undersampling: Sparkov PR-AUC 0.7403 (F1 0.6993), ULB 0.6575 (F1 0.7467).
  - Sparkov, no imbalance handling: logreg 0.1783 and linear SVM 0.1639 PR-AUC (the basic features are not linearly separable), decision tree 0.5773, KNN (subsampled) 0.5815.
  - Random undersampling gave the lowest PR-AUC of the four strategies for both random forest (0.8109) and XGBoost (0.8178) on Sparkov.

## Open issues
- ULB contains exact duplicate rows (count logged by `load_ulb`). The stratified split can place copies of the same row in train and test, which flatters ULB scores. They are kept to match the IEEE baseline; consider a deduplicated variant when reporting.
- Sparkov's lower test fraud rate means a validation-chosen threshold may transfer imperfectly.
- Sparkov has fraud-only cards (60 in train; an ad-hoc check also found val/test cards unseen in train carrying only fraud, not yet saved to a table). Card-history-length features may exploit a simulator artefact: plan an ablation with and without them, and write the unseen-card check to a table in the feature step.
- SVM is a linear SVM (LinearSVC) with sigmoid-calibrated probabilities, not an RBF kernel: RBF with probability estimates is impractical at 100k+ rows across all strategies. Report it as "linear SVM".
- ULB test has only 74 frauds, so PR-AUC differences of about 0.01 between the top ULB models are within noise. Baselines use one seed, default hyperparameters and no cross-validation.
- Best models were fit on train only (not refit on train+val). Sparkov validation PR-AUC (0.9225) is higher than test (0.8804); the test period has a lower fraud rate.
- `dataset/fraudTest.csv` leftover copy still present (git-ignored); delete once the file is closed.
- To run Python 3.11 outside the venv, uv installed it in `C:\Users\admin\.local\bin`, which is not on PATH. Collaborators need their own Python 3.11 install (see README).

## Next step
Step 4 (P1): behavioural and temporal card features (`src/features`), guided by `docs/eda_notes.md`: per-card velocity over 1h/24h/48h, time since previous transaction, amount vs card history (overall and per category), night flag and card's night share, card-history length (flagged for ablation). Computed in one chronological pass over train+val+test so each row sees only earlier rows of its card. Tests must prove no look-ahead (features at time t unchanged when later rows are added). Also write the unseen-card table.
