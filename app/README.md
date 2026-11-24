# app

Streamlit multipage app (`app.py` + `pages/`), deployed to Hugging Face Spaces (Docker).
The app never trains. It loads artifacts from `models/` and `results/`, uses `requirements-app.txt`, and must not import `torch_geometric`.
