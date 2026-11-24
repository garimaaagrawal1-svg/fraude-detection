# data

Datasets. Nothing in here is committed except this README and empty-folder markers.

- `raw/`: original CSVs, never modified. Sparkov: `fraudTrain.csv`, `fraudTest.csv` (primary). ULB: `creditcard.csv` (reference, IEEE baseline only).
- `processed/`: outputs of `src/data` and `src/features` (for example Parquet files). Can always be regenerated from `raw/`.
