"""Data page: exploratory figures for the Sparkov training split, each with a note computed from the tables."""

import streamlit as st

import sentinel_ui as ui

summary = ui.require_table("data_summary", "python -m src.run_data")
train = summary[(summary["dataset"] == "sparkov") & (summary["split"] == "train")].iloc[0]
ui.header("Data", f"Exploratory analysis of the Sparkov training split: {int(train['rows']):,} transactions, "
                  f"{train['start'][:10]} to {train['end'][:10]}. Validation and test are not used here.")

notes = ui.require_table("eda_figure_notes", "python -m src.run_eda")
for row in notes.itertuples():
    figure = ui.figure_file(f"eda/{row.figure}.png")
    st.subheader(row.title)
    image_col, text_col = st.columns([3, 2], vertical_alignment="center")
    if figure is None:
        image_col.warning(f"Figure `results/figures/eda/{row.figure}.png` is missing. Run `python -m src.run_eda`.")
    else:
        image_col.image(str(figure), width="stretch")
    text_col.markdown(row.observation)
    st.write("")

ui.footer()
