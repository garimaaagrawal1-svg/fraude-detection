# app

Streamlit multipage app, deployed to Hugging Face Spaces (Docker). Run from the project root: `streamlit run app/app.py`.

- `app.py`: Overview (headline numbers, architecture diagram, dataset summary) and page navigation
- `pages/1_Data.py`, `2_Baselines.py`, `3_Agents.py`: one page each
- `sentinel_ui.py`: shared paths, cached loaders, palette and layout helpers

The app never trains and never reads datasets. It loads artifacts from `results/` and `models/` only, uses `requirements-app.txt`, and must not import `torch_geometric`. Theme: `.streamlit/config.toml` in the project root.
