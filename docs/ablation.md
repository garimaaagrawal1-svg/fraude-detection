# Ablation and main comparison (Phase 2)

Code: `src/run_ablation.py`, `src/evaluation/bootstrap.py`, entry point `python -m src.run_ablation`. It needs the saved agents and fusion
(`run_agents`, `run_graph_agent`, `run_fusion`) and the Phase 1 baseline model. This page states no results: they are in
`results/tables/p2_ablation*.csv` and `p2_comparison*.csv`.

## Ablation

The fusion layer is refitted for every combination of the three agents: all three, each pair (one agent left out), and each agent alone. The rule and
the form are those of `run_fusion` (`docs/fusion.md`): raw scores recalibrated on the earlier half of validation, logistic regression (the form that was
selected on validation) fitted on the later half, test only scored. A fusion with one agent is a monotone recalibration of that agent, so it keeps that agent's ranking; the one difference is that the logit form treats risks below 0.0001 (or above 0.9999) as equal, which changes PR-AUC very slightly.

| Metric | Meaning |
|---|---|
| PR-AUC | area under the precision-recall curve on all test rows (primary), with its 95% interval |
| Recall at 80% precision | the highest recall reached on test at a precision of at least 0.8 (does not depend on a threshold) |
| F1 | F1 on test at the threshold that maximises F1 on the later half of validation |

Each row also gives the difference in PR-AUC to the all-three model with its paired 95% interval. `p2_ablation_weights.csv` has the learned weights of every combination.

## Main comparison

| Model | What it is |
|---|---|
| IEEE-style baseline | the best model of the Phase 1 grid (six classifiers x four imbalance strategies on the basic features), chosen by validation PR-AUC, scored from the saved model |
| XGBoost + engineered features | class-weighted XGBoost on the basic and engineered features, with the Phase 1 pipeline (standardised inputs), refitted |
| Graph agent | the saved graph agent (tabular + graph features + GNN embeddings), raw score |
| Sentinel fusion | the selected fusion model on the three recalibrated agent risks |

One threshold rule is used for all four, so the table can be read across: the best-F1 threshold on the later half of validation, applied to test.
(Earlier tables used other rules for some models: the full validation set for the Phase 1 models.) Every re-scored model is checked against the PR-AUC already published
in its earlier table, and the run stops if one differs. The soft-voting ensemble that mirrors the IEEE paper is in `p1_baselines.csv`; it is not the best of that grid.

## Bootstrap

95% percentile intervals for PR-AUC from 1000 resamples of the test set (seed 42). The primary interval resamples **cards**: all transactions of a card are drawn together,
because fraud comes in bursts on a card and single transactions are not independent. An interval from resampling single transactions is shown next to it (`*_rows`
columns) for comparison; it is narrower. All models are scored on the same resamples, so a difference between two models gets a **paired** interval
(`p2_comparison_differences.csv`); an interval that excludes zero means the difference is larger than the resampling noise of this test set.
Average precision under resample weights is computed from cumulative sums (`bootstrap.RankedScores`) and equals scikit-learn's weighted `average_precision_score`.

## Figures

`p2_ablation.png` (PR-AUC with intervals, recall at 80% precision and F1 per combination), `p2_comparison_pr_curves.png`, `p2_comparison_confusion.png`
(confusion matrices at each model's threshold, with the share of each actual class).

## Limits

- Intervals describe sampling of the test set only. Each model was fitted once with one seed, and the Phase 2 models share the same training data, so run-to-run
  variation is not in the intervals; differences of about 0.003 PR-AUC also appear from numeric noise alone (`p2_graph_agent_diagnostics.csv`).
- The threshold-free metrics (PR-AUC, recall at 80% precision) read the test labels to place the operating point; F1 uses a threshold fixed on validation.
- Rows of cards with at least 100 earlier transactions are reported without intervals.
- The unit of resampling is the card; days or merchants are also correlated and are not accounted for.
