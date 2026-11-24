# Sentinel progress

## Current phase
P1 Foundation (0-25%): data pipeline, EDA, baseline models, engineered features the first two agents (behaviour, temporal) Streamlit app v1 and the Phase 1 review pack done.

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

### Step 5: Feature engineering (2026-11-24)
- `src/features/common.py`: `History` (rows sorted by card and time; index arrays for strictly-earlier lookups), window counts and sums, expanding mean/std/median, grouped prior counts and sums. "Earlier" means same card and strictly earlier timestamp, so same-second rows (88 in the data) never see each other and results do not depend on row order.
- `src/features/behavioural.py` (7 features), `temporal.py` (6), `location.py` (4): 17 engineered features. Definitions in `docs/feature_definitions.md`.
- `src/features/build.py`: processes train+val+test in one chronological pass (a val/test row sees the card's earlier rows from earlier splits, never later ones) and writes `data/processed/features_{train,val,test}.parquet` (42 columns: ids, label, 21 basic, 17 engineered; NaN kept where undefined).
- `src/run_features.py` (`python -m src.run_features`): builds features, retrains XGBoost (class weights, same pipeline and validation-chosen threshold as the baseline) on basic and on basic+engineered features, writes `results/tables/p1_features.csv`, `p1_feature_importance.csv`, `p1_unseen_cards.csv` and `results/figures/p1_feature_importance_gain.png`. The re-run of the basic model reproduces the P1 baseline row exactly.
- `tests/test_features.py` (18 tests): a literal hand-worked 3-transaction example; vectorised code vs an independent slow loop reference on a synthetic frame with ties; dropping later rows, corrupting later rows (amounts, categories, merchants, locations, labels), shuffling rows, flipping labels, and removing other cards all leave earlier rows' features unchanged; and, on 3 real cards, saved features equal a recomputation, train features equal a train-only computation, and 40 rows match the slow reference. Full suite: 66 passed, 0 skipped.

Files changed: src/features/{common,behavioural,temporal,location,build}.py, src/run_features.py, src/evaluation/plots.py, tests/test_features.py, docs/feature_definitions.md, results/tables/p1_{features,feature_importance,unseen_cards}.csv, results/figures/p1_feature_importance_gain.png, PROGRESS.md.

### Step 6: Behaviour and temporal agents (2026-11-24)
- `src/agents/base.py`: `Agent` interface (`fit(train, val)`, `score(df)` -> float array in [0, 1], `save(path)`, `load(path)`, `name`); load raises TypeError for the wrong agent class.
- `src/agents/xgb_agent.py`: shared `XGBRiskAgent`: class-weighted XGBoost (same settings as the P1 baseline) trained on train only, then an isotonic regression fit on validation. `raw_score` (float64), `calibrate`, `score`.
- `src/agents/behaviour_agent.py`: 7 behavioural + 4 location features + `distance_km` (12 inputs; no raw amount, no category, no timing) plus an Isolation Forest anomaly score as a 13th input. The Isolation Forest (100 trees) is fit on the 1,092,673 genuine train rows, with NaN replaced by genuine-train medians.
- `src/agents/temporal_agent.py`: the 6 temporal features only. TODO left for an optional sequence model over the card's last 10 transactions (not built).
- `src/run_agents.py` (`python -m src.run_agents`): fits both agents, saves them to `models/agents/{behaviour,temporal}.joblib` (Git LFS, 424 KB and 148 KB), reloads them from disk and scores with the reloaded copies, writes `data/processed/agent_scores_{val,test}.parquet` (trans_num, behaviour_risk, temporal_risk, is_fraud) and the tables below.
- `tests/test_agents.py` (16 tests): interface and score range, learning sanity, save/load round trip and wrong-type load, each agent ignores the other's features, Isolation Forest medians come from genuine rows only, validation labels change only the calibration (raw scores identical), isotonic properties (monotone, preserves validation mean), and checks of the real score files (ids and labels match the feature files, range, saved agents reproduce the saved scores). Full suite: 82 passed.
- Bug found and fixed while testing: XGBoost returns float32 probabilities, which broke the isotonic step's monotonicity; `raw_score` now returns float64.

Files changed: src/agents/{base,xgb_agent,behaviour_agent,temporal_agent}.py, src/run_agents.py, tests/test_agents.py, models/agents/*.joblib, results/tables/p1_agents.csv, p1_agent_importance.csv, p1_agent_iforest.csv, p1_agent_correlation.csv, PROGRESS.md.

### Step 7: Streamlit app v1 (2026-11-24)
- `app/app.py` (Overview): 3-line description, headline PR-AUC (best baseline vs current best model on Sparkov, both chosen by validation PR-AUC, test PR-AUC reported), architecture diagram (`st.graphviz_chart`; solid blue = built, dashed grey = planned), dataset summary from `data_summary.csv`. Navigation uses `st.navigation` so the first page is titled "Overview"; the `pages/` files are referenced explicitly.
- `app/pages/1_Data.py`: the 7 EDA figures with their notes. `2_Baselines.py`: filters (dataset, threshold rule, model, strategy), sortable table with PR-AUC bars, Plotly PR-AUC chart (fixed colour per strategy), PR curves, and the engineered-features comparison (metrics, table, chart, importance figure, unseen-card caveat). `3_Agents.py`: explanation of each agent, `p1_agents.csv` table with filters, importance charts, Isolation Forest and correlation lines, saved agent file sizes.
- `app/sentinel_ui.py`: paths (only `results/` and `models/`), `st.cache_data` loaders, palette, headline logic, footer "Sentinel · M.Tech AI · GHRU Amravati" on every page.
- `.streamlit/config.toml` (project root): light theme using the project palette, `server.headless = true` (no browser auto-open or first-run email prompt), usage stats off.
- `src/evaluation/eda.py`: new `figure_notes()` writes `results/tables/eda_figure_notes.csv`, so the notes shown in the app are computed from the EDA tables (not typed) and live under `results/`. The per-figure notes in `notebooks/01_eda.ipynb` are separate static text with the same numbers.
- `streamlit run app/app.py` ran cleanly (health check OK, no warnings in the server log). Bugs found and fixed while testing: the dataset summary crashed because the `start`/`end` columns mix dates and seconds (read as text); two f-string syntax errors on Python 3.11; a headline sentence that wrongly said models were "scored once" on test; the cards note printed "nan" when no card is fraud-only.
- `tests/test_app.py` (19 tests): the app mentions no dataset path, parquet or `torch_geometric`; theme config; headline logic (validation-based, ignores ULB and subset rows, never below baseline); a missing table stops the page with a hint; every page renders with no errors or warnings and has the footer; Overview, Data, Baselines (filters, threshold switch, feature comparison numbers) and Agents pages show values equal to the CSVs; navigation. `tests/test_eda.py` gained note tests. Full suite: 102 passed. A deliberate change to the headline selection made a test fail, as intended.

Files changed: app/{app,sentinel_ui}.py, app/pages/{1_Data,2_Baselines,3_Agents}.py, app/README.md, .streamlit/config.toml, src/evaluation/eda.py, tests/{test_app,test_eda}.py, results/tables/eda_figure_notes.csv, README.md, PROGRESS.md.

### Step 8: Phase 1 review pack (2026-11-24)
- `docs/phase1_review.md`: title block, objectives, method (data, split, preprocessing, features, baselines, agents, app), results tables (each names its source CSV), figure list with paths and embeds, observations, problems faced and fixes, and the Phase 2 plan. `docs/phase1_slides.md`: 10 slides, 4 to 5 bullets each.
- Both documents are generated by code from `results/tables/*.csv` (`src/evaluation/phase1_docs.py`, entry point `python -m src.run_docs`), so numbers are not typed. Counts of features and inputs come from the project code.
- `src/evaluation/doc_check.py` is an independent checker. It extracts every number from the finished markdown and matches it to the CSVs (a table's numbers against its own source file), recomputes derived values, verifies counts and percentages quoted in sentences against independently computed values, and checks dates, source files and figure paths. It writes `docs/phase1_number_check.md`. Final result: PASS, 0 mismatches.
- What the check found on its first runs (all resolved, none were wrong numbers): sums that the text computes (Sparkov training-file rows, ULB total rows), the row count of `p1_baselines.csv`, and the system Python version observed at setup (3.14) were not CSV cells, so the checker now recomputes the sums independently and lists the others as documented constants. A weakness was also found: low-precision percentages (for example `0.68%`) could match an unrelated CSV value by coincidence, so percent tokens now match only a CSV fraction x 100, a percentage written in a CSV text cell, or a listed constant, and the rates and shares quoted in sentences have explicit independent claims.
- `tests/test_docs.py` (36 tests): documents on disk equal the generator output; report is current and PASS; required sections; every results table has a Source line naming an existing CSV; all 10 figures exist and are embedded; 8 to 10 slides with 3 to 5 bullets; 24 deliberate corruptions of the two documents are each flagged; generator spot checks against direct pandas. Full suite: 138 passed. No model code was changed.
- Wording rule applied: observations state only what the tables show (words such as "optimistic", "works", "useful" were replaced by the numbers or a neutral phrase).
- Encoding bug found and repaired: an earlier scripted edit had written two single-byte middle dots into `PROGRESS.md` (invalid UTF-8). It was repaired, and every tracked text file now decodes as UTF-8. Cause: Python's default text encoding on this machine is cp1252; scripts must pass `encoding="utf-8"`.

Files changed: docs/phase1_review.md, docs/phase1_slides.md, docs/phase1_number_check.md (new), src/evaluation/{phase1_docs,doc_check}.py (new), src/run_docs.py (new), tests/test_docs.py (new), PROGRESS.md (encoding repair and this entry).

## Metrics so far
No model metrics yet. Data summary in `results/tables/data_summary.csv` (rows, fraud, fraud rate, time range per split):
- Sparkov: train 1,099,023 / 6,350 fraud; val 197,652 / 1,156; test 555,719 / 2,145. The test fraud rate (0.386%) is below train (0.578%) and val (0.585%).
- ULB: train 199,364 / 344; val 42,721 / 74; test 42,722 / 74.
- App headline (computed by the app from the tables): best baseline 0.8804 PR-AUC (random forest + class weights) vs current best 0.9655 (XGBoost + class weights, basic + engineered features), shown as +0.0850.
- EDA (train split, `results/tables/eda_*.csv`): hours 22-03 hold 84.7% of fraud from 23.5% of transactions; 75.9% of fraud is $200-1,500; fraud rate 6.45% in a card's first 5 transactions vs 0.48% after 100; 60 of 968 cards are fraud-only.
- Baselines (`results/tables/p1_baselines.csv`, test set, threshold = best F1 on validation, model chosen by validation PR-AUC):
  - Sparkov best: random_forest / class_weight, PR-AUC 0.8804, precision 0.9118, recall 0.7860, F1 0.8443, ROC-AUC 0.9881 (validation PR-AUC 0.9225). Next: xgboost/smote 0.8770, random_forest/none 0.8720, xgboost/class_weight 0.8690.
  - ULB best: random_forest / smote, PR-AUC 0.8354, precision 0.8769, recall 0.7703, F1 0.8201, ROC-AUC 0.9577. Next: xgboost/smote 0.8338, xgboost/class_weight 0.8300.
  - Soft-voting + undersampling: Sparkov PR-AUC 0.7403 (F1 0.6993), ULB 0.6575 (F1 0.7467).
  - Sparkov, no imbalance handling: logreg 0.1783 and linear SVM 0.1639 PR-AUC (the basic features are not linearly separable), decision tree 0.5773, KNN (subsampled) 0.5815.
  - Random undersampling gave the lowest PR-AUC of the four strategies for both random forest (0.8109) and XGBoost (0.8178) on Sparkov.
- Engineered features (`results/tables/p1_features.csv`, Sparkov test, XGBoost with class weights, threshold = best F1 on validation):
  - basic (21 features): PR-AUC 0.8690, precision 0.8728, recall 0.7613, F1 0.8132, ROC-AUC 0.9965.
  - basic + engineered (38 features): PR-AUC 0.9655, precision 0.9507, recall 0.8909, F1 0.9199, ROC-AUC 0.9992. Validation PR-AUC 0.9123 -> 0.9818. Train time 8.5 s -> 15.7 s.
  - At the fixed 0.5 threshold F1 goes 0.4932 -> 0.9151.
  - Same comparison on the 555,556 test rows whose card has at least 100 earlier transactions (1,982 fraud): PR-AUC 0.8583 -> 0.9617, so the gain does not come from card cold-start rows.
  - Importance (`p1_feature_importance.csv`): engineered features hold 30.2% of average gain and 30.0% of total gain. Top engineered by average gain: is_night 11.7%, card_amt_24h 10.2%, card_txn_24h 2.2%. By total gain card_amt_24h is 20.2% and amt is 59.0%. The two gain measures rank features differently (e.g. cat_gas_transport: 13.0% average, 3.6% total), so the CSV keeps both.
  - Unseen cards (`p1_unseen_cards.csv`): validation has 137 rows on 15 cards absent from train and test has 163 rows on 16 cards; every one of those rows is fraud (fraud rate 1.0, against 0.52% and 0.36% on seen cards).
- Agents alone (`results/tables/p1_agents.csv`, Sparkov test, calibrated scores, threshold = best F1 on validation, which is 0.3333 for both):
  - behaviour: PR-AUC 0.3798, precision 0.5568, recall 0.3608, F1 0.4379, ROC-AUC 0.9151 (13 inputs).
  - temporal: PR-AUC 0.5572, precision 0.6201, recall 0.5655, F1 0.5916, ROC-AUC 0.9603 (6 inputs).
  - Each agent alone is far below the full XGBoost on basic + engineered features (PR-AUC 0.9655) because it sees only part of the features.
  - On test rows whose card has 100+ earlier transactions: behaviour PR-AUC 0.3125, temporal 0.5338.
  - Calibration: Brier score 0.00650 -> 0.00286 (behaviour) and 0.03446 -> 0.00232 (temporal); PR-AUC before calibration 0.3922 and 0.5729.
  - Isolation Forest score alone (`p1_agent_iforest.csv`): ROC-AUC 0.841, PR-AUC 0.1021 (fraud rate 0.0039). In the behaviour model it is the top input: 36.2% of average gain, 29.6% of total gain (`p1_agent_importance.csv`). Temporal: is_night 45.3% of average gain, card_amt_24h 32.6% (63.8% of total gain).
  - The two agents' test scores are weakly rank-correlated (Spearman 0.047, Pearson 0.407; `p1_agent_correlation.csv`).

## Open issues
- ULB contains exact duplicate rows (count logged by `load_ulb`). The stratified split can place copies of the same row in train and test, which flatters ULB scores. They are kept to match the IEEE baseline; consider a deduplicated variant when reporting.
- Sparkov's lower test fraud rate means a validation-chosen threshold may transfer imperfectly.
- Sparkov has fraud-only cards (60 in train; an ad-hoc check also found val/test cards unseen in train carrying only fraud, not yet saved to a table). Card-history-length features may exploit a simulator artefact: plan an ablation with and without them, and write the unseen-card check to a table in the feature step.
- SVM is a linear SVM (LinearSVC) with sigmoid-calibrated probabilities, not an RBF kernel: RBF with probability estimates is impractical at 100k+ rows across all strategies. Report it as "linear SVM".
- ULB test has only 74 frauds, so PR-AUC differences of about 0.01 between the top ULB models are within noise. Baselines use one seed, default hyperparameters and no cross-validation.
- Best models were fit on train only (not refit on train+val). Sparkov validation PR-AUC (0.9225) is higher than test (0.8804); the test period has a lower fraud rate.
- Decided (2026-11-24): the engineered features use each card's strictly earlier transactions across all splits (see CLAUDE.md data rules). Profiles are not frozen at the end of train.
- Cards unseen in train carry only fraud in val and test (137 and 163 rows), and 60 train cards are fraud-only: a simulator artefact. A model can score by "new card" without learning fraud behaviour. The gain on rows with 100+ earlier transactions (PR-AUC 0.8583 -> 0.9617) suggests the improvement is real on this data, but real-world performance on new cards is untested.
- The comparison is one XGBoost run, default hyperparameters, one seed, no confidence intervals. The other baseline models were not re-run on the engineered features.
- `is_night` as specified (22:00-04:59) includes hour 04, which the EDA found low-risk (0.11% fraud); `implied_speed_kmh` is built on synthetic merchant coordinates.
- Validation scores in `agent_scores_val.parquet` are calibrated by an isotonic regression fit on those same rows (their mean equals the validation fraud rate by construction), so validation metrics from them are optimistic. A fusion layer trained on them needs a separate split or cross-fitted calibration.
- Isotonic calibration costs some PR-AUC (ties and plateaus: 0.3922 -> 0.3798 and 0.5729 -> 0.5572), and the plateau value 0.3333 is the best-F1 threshold for both agents; the calibration is coarse because validation has only 1,156 frauds. On test the mean risk (0.0035 behaviour, 0.0048 temporal) differs from the test fraud rate (0.0039) because the fraud rate drifts between periods.
- The behaviour agent uses `card_txn_count`, `is_new_category` and `is_new_merchant`, so it can pick up the new-card artefact (cards unseen in train are all fraud). Mature-card metrics are reported alongside.
- Agent files are pickles of classes in `src.agents`, so the Streamlit app needs `src/` importable (or the agents re-exported in a pickle-free format) to load them.
- Agents use default XGBoost hyperparameters and one seed; no tuning or confidence intervals.
- The pages were verified structurally (Streamlit's test runner executes the real page scripts and checks their content) but I could not look at the rendered layout, spacing or Plotly charts: please review them in the browser and send layout feedback.
- Loaders use `st.cache_data` only; there is no `st.cache_resource` yet because v1 loads no models (it only lists saved agent file sizes). Loading agents later needs `src/` importable because they are pickles of `src.agents` classes.
- A temporary read-only viewer (outside the project, port 8501) is superseded by the app (default port 8501; it was run on 8502 while the viewer was up) and can be stopped.
- Decided (2026-11-24): for fusion, split validation by time (earlier half calibrates the agents, later half trains fusion and picks the threshold). The current `agent_scores_val.parquet` is calibrated on all of validation, so the fusion step must recalibrate the agents on the earlier half and re-score first.
- Fill in before the review: the guide's name (the documents show a placeholder) and confirm the student name (taken from the git user name, "Prasad M").
- The review pack is a snapshot generated from the current CSVs; rerun `python -m src.run_docs` after any Phase 1 table changes (a test fails if the files on disk are stale). The number check proves each number exists in the results and that quoted claims agree with them; it does not judge interpretation, and numbers with few digits can match by coincidence (covered by the explicit claims).
- `dataset/fraudTest.csv` leftover copy still present (git-ignored); delete once the file is closed.
- To run Python 3.11 outside the venv, uv installed it in `C:\Users\admin\.local\bin`, which is not on PATH. Collaborators need their own Python 3.11 install (see README).

## Next step
Phase 2 (graph and fusion), starting with the fusion layer on the two existing agents using the validation split decided in CLAUDE.md. Not started.
