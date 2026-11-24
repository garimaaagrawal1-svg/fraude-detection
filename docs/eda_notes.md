# EDA notes: findings for feature engineering

Source: Sparkov train split only (`data/processed/sparkov_train.parquet`, 1,099,023 rows, 2019-01-01 to 2020-04-01).
Every number below is in `results/tables/eda_*.csv` (written by `python -m src.run_eda`) and in `notebooks/01_eda.ipynb`.
Figures: `results/figures/eda/`.

## The 5 most useful findings

### 1. Fraud arrives in short bursts per card → velocity features
Each fraud card has a median of 10 fraud transactions, and the span from its first to its last fraud has a median of 45.1 hours (90th percentile 47.2 hours) (`eda_fraud_bursts.csv`).
**Features:** per-card transaction count and amount sum over the past 1 h, 24 h and 48 h; time since the card's previous transaction; count of high-amount transactions in the past 48 h.

### 2. Fraud amounts sit far above a card's normal spending → amount relative to history
The median fraud amount is $394.61, against $47.23 for genuine. 75.9% of fraud is between $200 and $1,500, where the fraud rate is 22.9% for $500–1,000 and 36.4% for $1,000–1,500 (`eda_amount_by_class.csv`, `eda_amount_bands.csv`, figure 02). No fraud is above $1,371.81, while 1,090 genuine transactions exceed $1,500. A second group (21.5% of fraud) is under $50.
**Features:** keep `amt` / `log_amt` (trees can learn the non-monotonic bands); add the amount's z-score and ratio against the card's past mean and median, and against the card's past amounts in the same category.

### 3. Fraud is concentrated at night → hour features plus deviation from the card's usual hours
Hours 22:00–03:59 carry 23.5% of transactions but 84.7% of fraud. The rate is 2.87% / 2.82% at 22:00 / 23:00 and 0.09–0.15% in hours 04–21 (`eda_fraud_rate_by_hour.csv`, figure 03).
**Features:** `hour` (already present), a night flag (22–03) and a cyclical hour encoding for linear models; the share of the card's past transactions made at night, so a night purchase on a daytime card stands out.

### 4. A card's first transactions are far riskier, and 60 cards hold only fraud → card-history length, with a caution
A transaction among a card's first 5 is fraud 6.45% of the time, against 0.48% once the card has 100 or more earlier transactions (`eda_fraud_rate_by_card_history.csv`). 60 of the 968 cards have only fraud transactions (7–19 each) (`eda_card_activity.csv`, figure 07).
**Features:** number of the card's earlier transactions and days since the card was first seen.
**Caution:** fraud-only cards look like an artefact of the Sparkov simulator. A history-length feature could score well here and fail on real data. Report results with and without it (an ablation).

### 5. Online shopping, misc online and grocery POS carry most fraud → category plus its interaction with amount
shopping_net (1.76%), misc_net (1.45%) and grocery_pos (1.41%) hold 58.4% of fraud from 21.9% of transactions. The lowest category, health_fitness (0.15%), is 12.0x below the highest (`eda_fraud_rate_by_category.csv`, figure 04).
**Features:** category one-hot columns (already present). Also the amount relative to the card's own history in that category. Optionally, a train-only category fraud rate, fitted out-of-fold so the target doesn't leak.

## Low-value signals (deprioritise)
- **Customer-to-merchant distance:** median 77.85 km for fraud, 78.21 km for genuine, and the 5th–95th percentiles differ by under 1.5 km (`eda_distance_by_class.csv`, figure 06). `distance_km` alone does not separate the classes. A per-card deviation from usual distance is still worth one test.
- **Calendar trend:** weekly fraud ranges from 28 to 175 across 63 full weeks (median 98), and its correlation with weekly volume is 0.13 (`eda_weekly_fraud.csv`, figure 05). There is no sustained trend to model as a feature. Weekly variation is a concern for drift (P3) rather than for features.
