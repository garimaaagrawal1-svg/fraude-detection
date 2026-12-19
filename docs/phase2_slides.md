# Phase 2 review: slide outline

Garima S · GHRU Amravati, M.Tech (Artificial Intelligence) · 2026-12-19

## Slide 1: Sentinel: Phase 2 review (Graph and fusion, 25 to 50%)

- Project: Sentinel: An Adaptive Multi-Agent Explainable Framework for Credit Card Fraud Detection
- Student: Garima S; guide: [guide name: to be filled in]
- GHRU Amravati, M.Tech (Artificial Intelligence); review date 2026-12-19
- Scope of this review: transaction graph, GNN, graph agent, fusion, ablation, comparison, inference and app pages

## Slide 2: Recap and objectives

- Phase 1 ended with the best baseline at PR-AUC 0.8804 and XGBoost on engineered features at 0.9655
- Phase 2 goal: add a graph view of the transactions and fuse three agents into one risk with bands
- Every split rule from Phase 1 still holds: no look-ahead, and validation split by time for the fusion

## Slide 3: Graph design

- Four node types (card, merchant, location, category); card-merchant edges are the transactions (1,099,023 in the train graph, 1,852,394 in the full graph)
- 968 cards and 693 merchants in the train graph; the full graph adds cards first seen later (999 cards in total)
- Why: location and category link cards that share no merchant; no node or edge carries a label
- The train graph is a prefix of the full graph: the same id is the same entity

## Slide 4: GNN setup

- Heterogeneous GraphSAGE, two layers, 64-dimensional, MLP edge head, weighted cross-entropy, early stopping on validation PR-AUC
- Weekly snapshots: a transaction sees only edges strictly before its window; tests scramble later edges and nothing changes
- Alone it reaches test PR-AUC 0.4948 (validation 0.6237): useful as an input, weak as a detector

## Slide 5: Hybrid graph agent

- XGBoost on 171 inputs: tabular features, three graph features and the GNN embeddings of the card and merchant
- Test PR-AUC 0.9487 for the full agent; 0.9689 for the same model on tabular features only
- Finding: the embeddings hurt on this data; the graph features alone are neutral

## Slide 6: Fusion

- The earlier half of validation recalibrates the agents; the later half trains the logistic-regression meta-learner and the threshold
- Selected form: logits of the three risks (cross-validated PR-AUC 0.9605 on the later half)
- Test PR-AUC 0.9469, above the mean (0.9071) and the maximum (0.8945) of the agents
- Critical band on test: 2,312 rows, fraud rate 84.73%, 91.33% of all fraud

## Slide 7: Ablation

- All three agents 0.9469; without the graph agent 0.7582; graph agent alone 0.9380
- Without the behaviour agent 0.9487: it adds nothing here
- Behaviour alone 0.3696, temporal alone 0.5597

## Slide 8: Comparison with confidence intervals

- IEEE-style baseline: PR-AUC 0.8804 (95% interval by card 0.8618 to 0.8978)
- XGBoost + engineered features: PR-AUC 0.9655 (95% interval by card 0.9574 to 0.9733)
- Graph agent: PR-AUC 0.9487 (95% interval by card 0.9354 to 0.9609)
- Sentinel fusion: PR-AUC 0.9469 (95% interval by card 0.9335 to 0.9585)
- Fusion minus baseline: 0.0664 (interval 0.0487 to 0.0832); fusion minus XGBoost on engineered features: -0.0186 (interval -0.0281 to -0.0107)

## Slide 9: What improved since Phase 1

- Test PR-AUC 0.8804 to 0.9469 against the IEEE-style baseline
- Single agents: behaviour 0.3798 and temporal 0.5572 (Phase 1) to graph 0.9487
- Scoring in 48.5 ms per transaction; three new app pages
- Not improved: the fusion does not beat plain XGBoost on the engineered features

## Slide 10: Problems faced and risks

- Newest torch cannot run the pinned torch-geometric: versions pinned; the Colab run is still to do (GNN trained on CPU)
- No neighbour sampler available: weekly snapshots instead, which are also easy to test for leaks
- Look-ahead hazards found and removed: final embeddings, and a merchant share that contained its own label
- Fusion rule written after seeing a test table: disclosed, all forms reported
- Risk: embeddings hurt; one seed; nothing committed yet

## Slide 11: Plan for Phase 3 (50 to 75%): adaptive and privacy

- Drift monitor on the fraud rate and on score distributions
- Adaptive fusion weights and band thresholds
- Federated training across simulated banks, compared with the centralised agents
- Fix the embeddings (cross-fitted GNN or static features), several seeds, Colab run

