# data/samples

`demo_transactions.parquet` is a small sample for the Streamlit app and the inference tests.
Rebuild it with `python -m src.run_inference --rebuild`.

- 10 test-period cards, 10 fraud and 10 genuine demo transactions each (200 demo rows, `is_demo == True`).
- The other rows are those cards' earlier transactions (the history the pipeline needs). `split` says which split each row came from.
- Columns: cc_num, trans_num, trans_time, merchant, category, amt, merch_lat, merch_long, distance_km, city_pop, age, is_male, is_fraud, split, is_demo.
- No personal columns: first, last, street, dob, job, zip, city, state, home lat/long and gender are absent.
  `cc_num` is the synthetic Sparkov card number; it is kept because it keys the saved embeddings.
