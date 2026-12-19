"""Inference pipeline: score one transaction with the saved agents and the fusion layer.

Nothing in this package imports torch or torch_geometric (a test checks this in a fresh interpreter), so it runs with the
slim app dependencies: numpy, pandas, scikit-learn, xgboost and joblib. The GNN reaches it as saved embeddings.
"""
