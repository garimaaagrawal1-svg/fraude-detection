# Engineered feature definitions (Sparkov)

Code: `src/features/{behavioural,temporal,location}.py`, combined by `src/features/build.py`.
Output: `data/processed/features_{train,val,test}.parquet` (ids, label, 21 basic features, 17 engineered features).

## History rule

A feature for transaction *i* uses only transactions *j* of the **same card** with `trans_time_j < trans_time_i` (strictly earlier).

- Same-second transactions of a card do not count as history for each other, so results do not depend on how ties are ordered (88 rows in the data share a card and second with another row).
- Train, validation and test are processed in one chronological pass. A validation or test transaction therefore sees the card's earlier transactions from earlier splits, as production would. It never sees later ones.
- Labels are never read. Flipping `is_fraud` changes no feature (tested).
- Where a statistic is undefined (no earlier transaction, or fewer than two for a standard deviation) the value is NaN. XGBoost handles NaN natively. Flags that describe novelty (`is_new_category`, `is_new_merchant`) are 1 for a card's first transaction.

## Behavioural

| Feature | Definition |
|---|---|
| `card_amt_mean` | Running mean of the card's earlier amounts |
| `card_amt_std` | Running sample standard deviation (ddof = 1; needs 2 or more earlier rows) |
| `amt_zscore` | (amt - mean) / std; NaN if std is undefined or below 1e-9 |
| `amt_over_card_median` | amt divided by the running median amount |
| `is_new_category` | 1 if the card never bought in this category before |
| `card_category_spend_share` | Earlier spend in this category / earlier total spend |
| `card_txn_count` | Number of earlier transactions of the card |

## Temporal

| Feature | Definition |
|---|---|
| `card_txn_1h`, `card_txn_24h` | Earlier transactions in `[t - 1 h, t)` and `[t - 24 h, t)` |
| `card_amt_24h` | Total amount in the 24 h window |
| `secs_since_prev` | Seconds since the card's previous transaction |
| `is_night` | 1 if the hour is 22:00 to 04:59. The EDA found hours 22 to 03 high-risk and hour 04 ordinary (0.11% fraud), so the flag includes one low-risk hour; the raw `hour` feature is also present |
| `burst_score` | `card_txn_1h` / the card's average hourly rate so far. Rate = earlier transactions / hours since the card's first transaction, with elapsed time floored at 1 h. About 1 is a normal hour; higher is a burst |

## Location

| Feature | Definition |
|---|---|
| `distance_km` | Customer home to merchant (basic feature, row-level) |
| `card_median_distance_km` | Running median of `distance_km` over earlier transactions |
| `distance_deviation_km` | `distance_km` minus that median (signed) |
| `implied_speed_kmh` | Haversine distance between the previous and the current merchant location / time between them. Time is in whole seconds (at least 1 s), so very short gaps give very large speeds; trees are insensitive to the scale |
| `is_new_merchant` | 1 if the card never bought at this merchant before |

## Known caveats

- Several features are NaN or "new" flags for a card's first transactions. Earlier EDA found fraud far more common there (6.45% among a card's first 5 transactions) and 60 cards that are entirely fraud. Gains on rows with long history are reported separately in `results/tables/p1_features.csv` (`eval_rows`).
- Merchant coordinates in Sparkov are synthetic and drawn near the customer, so `implied_speed_kmh` measures the simulator's geography as much as real travel.
