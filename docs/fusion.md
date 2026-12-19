# Fusion of the agents (Phase 2)

Code: `src/fusion/stacking.py`, `src/fusion/risk_bands.py`, entry point `python -m src.run_fusion`. It needs the three saved agents
(`run_agents`, `run_graph_agent`). This page states no results: they are in `results/tables/p2_fusion*.csv`.

## The rule it follows

The validation period is split by time at the midpoint of its span (CLAUDE.md):

| Part | Used for |
|---|---|
| earlier half | recalibrating each agent's raw score (isotonic regression) |
| later half | fitting the logistic-regression meta-learner, choosing the form of the meta-learner, and choosing every method's threshold |
| test | scoring only |

The calibrators stored with the agents were fitted on all of validation, so the stored `*_risk` columns are not fusion inputs. `run_fusion` recomputes
the raw scores from the saved agents (and checks that each agent's own calibrator turns them back into the stored columns), then recalibrates.
The model records the last time used for calibration and the first time used for fitting, and a test requires the first to be earlier.

## Meta-learner

Ordinary logistic regression (L2, C = 1, no class weights, so the output is a probability, `final_risk`) on the three recalibrated risks.
Three forms are fitted: on the risks, on their logits, and on the risks plus their pairwise products. The form is chosen **on validation only**:
the variant with the highest pooled out-of-fold PR-AUC (5-fold stratified cross-validation) on the later half. The weights of all variants are in
`p2_fusion_weights.csv`; weights act on the log-odds. The selection table is `p2_fusion_selection.csv`.

## Comparison

On test, with the same recalibrated risks and the threshold of each method chosen on the later half of validation: each agent alone; the best single agent
(highest PR-AUC on the later half of validation, never on test); the mean of the three risks; the maximum of the three risks; and the three fusion variants.
Reported on all test rows and on rows whose card has at least 100 earlier transactions, at a fixed 0.5 threshold and at the validation best-F1 threshold.

## Risk bands

Each boundary is a **precision target** on the later half of validation: the lowest score `t` such that, among validation transactions with `score >= t`, the fraud
share is still at least the target. Defaults: Critical 0.90, High 0.50, Medium 0.10; below Medium is Low. The targets are choices, set in
`risk_bands.DEFAULT_TARGETS`; the thresholds follow from them (`models/fusion/bands.json`). Tied scores are never split, and a target that cannot be reached leaves
its band empty. The precision of a boundary is cumulative ("everything at or above"), so the fraud rate inside one band is lower than its boundary's target; both are in
`p2_fusion_bands.csv`, for the validation rows the thresholds were set on and for test.

## Outputs

`models/fusion/fusion_lr.joblib` (the selected model with its three calibrators), `weights.json`, `bands.json`; `data/processed/fused_test.parquet`
(`trans_num`, `is_fraud`, `final_risk`, `risk_band` and the three recalibrated risks as `*_risk_recal`, which differ from the `*_risk` columns of `agent_scores_*.parquet`);
`results/tables/p2_fusion.csv`, `p2_fusion_weights.csv`, `p2_fusion_split.csv`, `p2_fusion_selection.csv`, `p2_fusion_bands.csv`, `p2_fusion_diagnostics.csv`;
`results/figures/p2_fusion_weights.png`.

## Limits

- **Isotonic calibration on half of validation creates ties.** It collapses an agent's scores to a few hundred distinct values, which loses ranking resolution.
  `p2_fusion_diagnostics.csv` compares no calibration, isotonic and sigmoid (Platt) calibration on the earlier half: sigmoid keeps the ranking. Part of any fusion gain
  over a single recalibrated agent can be nothing more than other agents breaking those ties.
- **The graph agent already contains every tabular feature**, so the behaviour and temporal agents have little left to add; the weights show it.
- **Thresholds and bands are set on validation.** The fraud rate of the test period differs from validation, so test precision and recall differ from the targets.
- The fusion layer is fitted on three numbers per transaction and a few hundred frauds, so its weights carry some uncertainty; no confidence intervals have been computed.
