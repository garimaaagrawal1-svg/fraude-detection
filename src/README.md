# src

All reusable project code. Each step has an entry point runnable as `python -m src.run_<name>`.

- `config.py`: paths, `SEED`, `set_seed()`
- `data/`: loading, cleaning, time-based splits
- `features/`: behavioural and temporal features (past transactions of the same card only)
- `agents/`: detector agents
- `graph/`: transaction graph and GNN embeddings
- `fusion/`: combining agent outputs
- `drift/`: concept-drift detection and adaptation
- `federated/`: federated learning
- `rl/`: reinforcement-learning components
- `xai/`: explanations
- `evaluation/`: metrics, thresholds, tables and figures
- `inference/`: loading artifacts and scoring (used by the app)
