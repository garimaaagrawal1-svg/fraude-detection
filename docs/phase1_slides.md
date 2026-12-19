# Phase 1 review: slide outline

Garima S · GHRU Amravati, M.Tech (Artificial Intelligence) · 2026-11-24

## Slide 1: Sentinel: Phase 1 review (Foundation, 0 to 25%)

- Project: Sentinel: An Adaptive Multi-Agent Explainable Framework for Credit Card Fraud Detection
- Student: Garima S; guide: [guide name: to be filled in]
- GHRU Amravati, M.Tech (Artificial Intelligence); review date 2026-11-24
- Scope of this review: data, baselines, features, first two agents, first app

## Slide 2: Problem and objectives

- Card fraud is rare, and the fraud rate shifts between periods (0.58% in validation, 0.39% in test)
- Sentinel combines specialist agents, adapts to drift, protects privacy and explains decisions
- Phase 1 goal: a reproducible foundation and honest baselines to improve on
- Primary metric is PR-AUC, because fraud is only 0.58% of Sparkov training rows

## Slide 3: Data and leakage-safe splits

- Sparkov (primary): 1,099,023 train, 197,652 validation, 555,719 test transactions, split by time
- Validation is the last 15% of the training period; nothing is shuffled across time
- ULB (reference): stratified 70/15/15 split, test has 74 frauds
- Scalers and encoders fitted on train only; personal fields removed
- Fraud rate drops from 0.58% in validation to 0.39% in test

## Slide 4: What the data shows (EDA)

- Hours 22:00 to 03:59 carry 23.5% of transactions but 84.7% of fraud
- Median fraud amount is $394.61 against $47.23 for genuine
- shopping_net, misc_net, grocery_pos have the highest fraud rates (58.4% of fraud together)
- Customer-to-merchant distance does not separate the classes on its own

## Slide 5: Pipeline and feature engineering

- 21 basic features and 17 engineered card-history features
- Behavioural, temporal and location groups; each uses only the card's strictly earlier transactions
- Tests recompute features by hand and prove later rows never change earlier features
- Every metric is written to a CSV by code and shown in the app

## Slide 6: Baselines

- 6 classifiers × 4 imbalance strategies + soft-voting ensemble on both datasets
- Best on Sparkov: random forest with class weights, PR-AUC 0.8804
- Best on ULB: random forest with SMOTE, PR-AUC 0.8354
- Soft-voting ensemble (IEEE setup): 0.7403 on Sparkov, below the best single model
- Fixed 0.5 threshold gives F1 0.4932 for XGBoost; the validation threshold gives 0.8132

## Slide 7: Engineered features: effect

- XGBoost PR-AUC 0.8690 to 0.9655 (+0.0965) with the engineered features
- Recall 0.7613 to 0.8909; precision 0.8728 to 0.9507
- Gain holds on cards with 100+ earlier transactions: 0.8583 to 0.9617
- Engineered features carry 30.2% of average gain; top engineered: is_night

## Slide 8: Agents: behaviour and temporal

- Behaviour agent (13 inputs, with an Isolation Forest score): PR-AUC 0.3798
- Temporal agent (6 inputs): PR-AUC 0.5572
- Isotonic calibration cuts the Brier score from 0.00650 to 0.00286 (behaviour)
- Weak rank correlation between the two agents (0.05) suggests complementary signals for fusion
- Common interface: fit, score in [0, 1], save, load

## Slide 9: Problems faced and risks

- New-card quirk: all 137 validation and 163 test rows on unseen cards are fraud
- Mitigation: report results on cards with 100+ earlier transactions as well
- Calibration is fitted on validation, so validation scores are in-sample; fusion will use a time-split validation
- Single seed, default hyperparameters, no confidence intervals yet

## Slide 10: Plan for Phase 2 (25 to 50%): graph and fusion

- Graph agent: card and merchant graph, GNN embeddings trained in Colab, saved for the app
- Fusion layer: stacked model on the later half of validation, compared with the best single model (0.9655)
- Re-run all baselines on engineered features; add bootstrap confidence intervals and several seeds
- Extend the app and prepare the Phase 2 review pack
