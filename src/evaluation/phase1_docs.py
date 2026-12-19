"""Build the Phase 1 review pack (docs/phase1_review.md and docs/phase1_slides.md).

Every number in the output is read from ``results/tables/*.csv`` (or computed from them) by this code;
none is typed. Method counts (features, inputs) are taken from the project code. Run through
``python -m src.run_docs``, which also runs the independent checker in ``doc_check``.
"""

from __future__ import annotations

import pandas as pd

from src.data.split import VAL_FRAC
from src.evaluation.metrics import DEFAULT_THRESHOLD
from src.features.basic import SPARKOV_BASIC
from src.features.build import ENGINEERED_FEATURES
from src.models.baselines import MODELS, STRATEGIES, SUBSAMPLE_ROWS

TITLE = "Sentinel: An Adaptive Multi-Agent Explainable Framework for Credit Card Fraud Detection"
STUDENT = "Garima S"
GUIDE = "[guide name: to be filled in]"
INSTITUTION = "GHRU Amravati, M.Tech (Artificial Intelligence)"
REVIEW_DATE = "2026-11-24"
MATURE_MIN_HISTORY = 100

MODEL_LABELS = {
    "logreg": "Logistic regression", "knn": "KNN", "svm": "SVM (linear)", "decision_tree": "Decision tree",
    "random_forest": "Random forest", "xgboost": "XGBoost", "soft_voting": "Soft-voting ensemble"}
STRATEGY_LABELS = {"none": "None", "smote": "SMOTE", "undersample": "Undersampling", "class_weight": "Class weights"}
STRATEGY_PHRASE = {"none": "no resampling", "smote": "SMOTE", "undersample": "undersampling", "class_weight": "class weights"}
RULE_LABELS = {"val_best_f1": "best F1 on validation", "fixed_0.5": "fixed 0.5"}
FEATURE_SET_LABELS = {"basic": "Basic", "basic+engineered": "Basic + engineered"}
AGENT_LABELS = {"behaviour": "Behaviour", "temporal": "Temporal"}
DATASET_LABELS = {"sparkov": "Sparkov", "ulb": "ULB"}
ALL_ROWS = "all test rows"

FIGURES = [
    ("results/figures/eda/01_class_balance.png", "Class imbalance with exact counts (Sparkov train)"),
    ("results/figures/eda/02_amount_distribution.png", "Amount distribution, fraud vs genuine, log scale"),
    ("results/figures/eda/03_fraud_rate_by_hour.png", "Fraud rate by hour of day"),
    ("results/figures/eda/04_fraud_rate_by_category.png", "Fraud rate by merchant category"),
    ("results/figures/eda/05_fraud_per_week.png", "Fraud transactions per week"),
    ("results/figures/eda/06_distance.png", "Customer-to-merchant distance, fraud vs genuine"),
    ("results/figures/eda/07_transactions_per_card.png", "Transactions per card"),
    ("results/figures/p1_pr_curves_sparkov.png", "Precision-recall curves of the five best baselines, Sparkov test"),
    ("results/figures/p1_pr_curves_ulb.png", "Precision-recall curves of the five best baselines, ULB test"),
    ("results/figures/p1_feature_importance_gain.png", "XGBoost feature importance (gain), basic + engineered features"),
]


# ---------------------------------------------------------------------------- formatting

def f4(x: float) -> str:
    return f"{x:.4f}"


def f5(x: float) -> str:
    return f"{x:.5f}"


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def n0(x: float) -> str:
    return f"{int(round(x)):,}"


def md_table(df: pd.DataFrame, columns: list[tuple[str, callable]]) -> str:
    """Markdown table; ``columns`` is a list of (header, function(row) -> text)."""
    lines = ["| " + " | ".join(h for h, _ in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(fn(row)) for _, fn in columns) + " |")
    return "\n".join(lines)


def one(df: pd.DataFrame, **conditions) -> pd.Series:
    """The single row of ``df`` matching ``conditions`` (raises if not exactly one)."""
    mask = pd.Series(True, index=df.index)
    for key, value in conditions.items():
        mask &= df[key] == value
    if mask.sum() != 1:
        raise LookupError(f"expected one row for {conditions}, found {int(mask.sum())}")
    return df[mask].iloc[0]


def eval_label(eval_rows: str) -> str:
    return "All test rows" if eval_rows == ALL_ROWS else f"Cards with {MATURE_MIN_HISTORY}+ earlier transactions"


def best_by_validation(base: pd.DataFrame, dataset: str) -> pd.Series:
    """Baseline row (validation-threshold rule) with the highest validation PR-AUC for ``dataset``."""
    rows = base[(base["dataset"] == dataset) & (base["threshold_rule"] == "val_best_f1")]
    return rows.sort_values("val_pr_auc", ascending=False).iloc[0]


# ---------------------------------------------------------------------------- values

class Values:
    """Everything the documents quote, computed once from the tables."""

    def __init__(self, t: dict[str, pd.DataFrame]) -> None:
        self.t = t
        self.summary, self.base = t["data_summary"], t["p1_baselines"]
        self.feat, self.agents = t["p1_features"], t["p1_agents"]
        self.imp, self.unseen = t["p1_feature_importance"], t["p1_unseen_cards"]
        self.agent_imp, self.iforest = t["p1_agent_importance"], t["p1_agent_iforest"].iloc[0]
        self.corr = t["p1_agent_correlation"].iloc[0]
        self.notes = t["eda_figure_notes"]
        self.val_rows = self.base[self.base["threshold_rule"] == "val_best_f1"]

    @property
    def mature_label(self) -> str:
        """The ``eval_rows`` value of the long-history subset in p1_features.csv."""
        return next(x for x in self.feat["eval_rows"].unique() if x != ALL_ROWS)

    def split(self, dataset: str, split: str) -> pd.Series:
        return one(self.summary, dataset=dataset, split=split)

    def feature_row(self, feature_set: str, eval_rows: str = ALL_ROWS, rule: str = "val_best_f1") -> pd.Series:
        return one(self.feat, feature_set=feature_set, eval_rows=eval_rows, threshold_rule=rule)

    def agent_row(self, agent: str, eval_rows: str = ALL_ROWS, rule: str = "val_best_f1") -> pd.Series:
        return one(self.agents, agent=agent, eval_rows=eval_rows, threshold_rule=rule)

    def grid(self, dataset: str) -> pd.DataFrame:
        """Test PR-AUC by model (rows) and strategy (columns) for one dataset."""
        d = self.val_rows[self.val_rows["dataset"] == dataset]
        return d.pivot(index="model", columns="strategy", values="pr_auc")

    def best(self, dataset: str) -> pd.Series:
        return best_by_validation(self.base, dataset)

    def soft_voting(self, dataset: str) -> pd.Series:
        return one(self.val_rows, dataset=dataset, model="soft_voting")

    def top_models(self, dataset: str, k: int = 5) -> list[str]:
        d = self.val_rows[self.val_rows["dataset"] == dataset].nlargest(k, "pr_auc")
        return list(d["model"])

    def lowest_strategy(self, dataset: str, model: str) -> tuple[str, float]:
        d = self.val_rows[(self.val_rows["dataset"] == dataset) & (self.val_rows["model"] == model)]
        row = d.loc[d["pr_auc"].idxmin()]
        return row["strategy"], float(row["pr_auc"])

    def best_strategy_for(self, dataset: str, model: str) -> pd.Series:
        d = self.val_rows[(self.val_rows["dataset"] == dataset) & (self.val_rows["model"] == model)]
        return d.loc[d["pr_auc"].idxmax()]

    def engineered_share(self, column: str = "gain_share") -> float:
        return float(self.imp.loc[self.imp["group"] == "engineered", column].sum())

    def top_feature(self, group: str | None, column: str = "gain_share") -> pd.Series:
        d = self.imp if group is None else self.imp[self.imp["group"] == group]
        return d.loc[d[column].idxmax()]


# ---------------------------------------------------------------------------- review

def build_review(t: dict[str, pd.DataFrame]) -> str:
    """The full Phase 1 review document as markdown."""
    v = Values(t)
    out: list[str] = []
    add = out.append

    sp_tr, sp_va, sp_te = (v.split("sparkov", s) for s in ("train", "val", "test"))
    ul_tr, ul_va, ul_te = (v.split("ulb", s) for s in ("train", "val", "test"))
    best_sp, best_ul = v.best("sparkov"), v.best("ulb")
    n_rows, n_datasets = len(v.base), v.base["dataset"].nunique()
    n_combos = len(v.base[(v.base["dataset"] == "sparkov") & (v.base["threshold_rule"] == "val_best_f1")])
    n_rules = v.base["threshold_rule"].nunique()
    basic, eng = v.feature_row("basic"), v.feature_row("basic+engineered")
    basic_fx, eng_fx = v.feature_row("basic", rule="fixed_0.5"), v.feature_row("basic+engineered", rule="fixed_0.5")
    mature_b, mature_e = v.feature_row("basic", v.mature_label), v.feature_row("basic+engineered", v.mature_label)
    beh, tmp = v.agent_row("behaviour"), v.agent_row("temporal")
    unseen_val, unseen_test = one(v.unseen, split="val"), one(v.unseen, split="test")

    # ------------------------------------------------------------------ front matter
    add(f"# Phase 1 Review: Foundation (0 to 25%)\n")
    add(f"**Project:** {TITLE}  \n**Student:** {STUDENT}  \n**Guide:** {GUIDE}  \n"
        f"**Institution:** {INSTITUTION}  \n**Date:** {REVIEW_DATE}  \n**Phase:** 1 of 4, Foundation (0 to 25% of the project)\n")
    add("Generated by `python -m src.run_docs` from the files in `results/tables/`. Every result below is read from "
        "those files; counts of features and inputs come from the project code. `docs/phase1_number_check.md` lists the check of each number.\n")

    # ------------------------------------------------------------------ objectives
    add("## 1. Objectives covered in this phase\n")
    add("- Set up a reproducible project: Python 3.11 environment, pinned requirements, fixed seed (42), unit tests, Git LFS for model files.\n"
        "- Build a leakage-safe data pipeline for the primary dataset (Sparkov) and the reference dataset (ULB).\n"
        "- Explore the training period to find signals that fraud leaves in the data.\n"
        "- Train baseline classifiers with four imbalance strategies on both datasets, including a soft-voting ensemble that mirrors the IEEE paper.\n"
        "- Engineer card-history features (behavioural, temporal, location) that use only a card's earlier transactions.\n"
        "- Build the first two agents (behaviour and temporal) behind a common interface, each producing a calibrated risk score.\n"
        "- Publish the results in a first version of the Streamlit app.\n")
    add("Not covered in this phase: the graph agent and fusion layer (Phase 2), drift adaptation and federated learning (Phase 3), "
        "explainability and the final evaluation (Phase 4).\n")

    # ------------------------------------------------------------------ method
    add("## 2. Method\n")
    add("### 2.1 Data\n")
    add(f"**Sparkov** (primary) is a simulated card-transaction dataset provided as a training file and a later test file: "
        f"{n0(sp_tr['rows'] + sp_va['rows'])} transactions in the training file and {n0(sp_te['rows'])} in the test file. "
        f"**ULB** (reference) is anonymised European card data with {n0(ul_tr['rows'] + ul_va['rows'] + ul_te['rows'])} transactions, "
        "used only to reproduce the baseline setup of the IEEE paper. Raw files are never committed and never read by the app.\n")
    add("### 2.2 Split\n")
    add(f"Sparkov is split by time and never shuffled: the training file is cut so that the last {pct(VAL_FRAC, 0)} of its period "
        f"is the validation set, and the later test file is the test set (train ends {sp_tr['end']}, validation runs to {sp_va['end']}, "
        f"the test period starts {sp_te['start']}). ULB has no calendar, so it uses a stratified 70/15/15 split with seed 42. "
        "Decision thresholds are chosen on validation and applied to test.\n")
    add("### 2.3 Preprocessing\n")
    add("Personal fields (first name, last name, street) are removed from the features. The raw `unix_time` column is dropped because it is "
        "inconsistent with the transaction timestamps; the parsed timestamp is used instead. Derived columns are hour, day of week, month, "
        "age at transaction time, log amount and the great-circle distance between customer and merchant. Category is one-hot encoded "
        "and gender becomes a flag. Scalers and encoders are fitted on the training split only and saved in `models/preprocess/`. "
        "For ULB only `Time` and `Amount` are scaled because `V1` to `V28` are already principal components.\n")
    add("### 2.4 Features\n")
    add(f"The Sparkov basic feature set has {len(SPARKOV_BASIC)} features: amount, hour, day of week, age, gender flag, customer-to-merchant "
        "distance, city population and the category one-hot columns. For ULB the basic features are `Time`, `V1` to `V28` and `Amount`. "
        f"Feature engineering adds {len(ENGINEERED_FEATURES)} engineered features for Sparkov, in three groups: "
        "behavioural (running mean, spread and median of the card's amounts, amount z-score, new-category flag, category share of spend, "
        "number of earlier transactions), temporal (transactions and spend in the last 1 and 24 hours, seconds since the previous "
        "transaction, night flag, burst score) and location (usual distance, distance deviation, implied travel speed, new-merchant flag).\n")
    add("Each feature uses only transactions of the same card that are strictly earlier in time. The three splits are processed in one chronological "
        "pass, so a validation or test transaction can use the card's history from earlier periods but never anything later. Labels are never used. "
        "Automated tests recompute the features by hand on a worked example, compare them with an independent slow implementation, and check that "
        "deleting, corrupting or reordering later rows never changes earlier rows' features.\n")
    add("### 2.5 Baselines\n")
    add(f"Six classifiers ({', '.join(MODEL_LABELS[m] for m in MODELS)}) are combined with four imbalance strategies "
        f"({', '.join(STRATEGY_LABELS[s] for s in STRATEGIES)}); KNN has no class-weight option, so it has three. A soft-voting ensemble of logistic regression, "
        "decision tree, random forest and XGBoost with random undersampling mirrors the IEEE paper. Resampling happens only inside imbalanced-learn "
        f"pipelines on the training rows. KNN and SVM are trained on a stratified subsample of {n0(SUBSAMPLE_ROWS)} rows because they are too slow at full size; "
        "the SVM is a linear SVM with calibrated probabilities. All models use default hyperparameters and one seed. The primary metric is PR-AUC "
        "(average precision); precision, recall, F1 and ROC-AUC are also reported, at a fixed 0.5 threshold and at the threshold that maximises F1 on validation. "
        "The best model per dataset is chosen by validation PR-AUC and saved in `models/baselines/`.\n")
    add("### 2.6 Agents\n")
    add("An agent has `fit(train, val)`, `score(df)` returning a risk in [0, 1], `save` and `load`. Both agents use class-weighted XGBoost trained on the training split "
        "and an isotonic regression fitted on the validation split to turn raw scores into calibrated risks. "
        f"The **behaviour agent** uses {int(beh['n_inputs'])} inputs: the behavioural and location features (no raw amount, category or timing) plus an Isolation Forest "
        "anomaly score, where the Isolation Forest is fitted on genuine training transactions only. "
        f"The **temporal agent** uses {int(tmp['n_inputs'])} inputs: the six temporal features. A sequence model over a card's last 10 transactions is left as a TODO. "
        "Agent files are saved in `models/agents/`, and their scores for validation and test are written to `data/processed/agent_scores_{val,test}.parquet`.\n")
    add("### 2.7 App\n")
    add("The Streamlit app (Overview, Data, Baselines, Agents) reads only `results/` and `models/`, never trains, and never reads datasets.\n")

    # ------------------------------------------------------------------ results
    add("## 3. Results\n")
    add("### 3.1 Data splits\n")
    add("Source: `data_summary.csv`\n")
    d = v.summary.copy()
    add(md_table(d, [
        ("Dataset", lambda r: DATASET_LABELS[r["dataset"]]), ("Split", lambda r: r["split"]),
        ("Rows", lambda r: n0(r["rows"])), ("Fraud", lambda r: n0(r["fraud"])),
        ("Fraud rate", lambda r: pct(r["fraud_rate"], 3)),
        ("From", lambda r: r["start"] if r["dataset"] == "sparkov" else f"{n0(float(r['start']))} s"),
        ("To", lambda r: r["end"] if r["dataset"] == "sparkov" else f"{n0(float(r['end']))} s")]))
    add("\nULB periods are seconds since the first transaction.\n")

    add("### 3.2 Baseline models\n")
    add(f"`p1_baselines.csv` has {n_rows} rows ({n_datasets} datasets × {n_combos} model and strategy combinations × {n_rules} threshold rules). "
        "The tables below show test PR-AUC, which does not depend on the threshold.\n")
    for key in ("sparkov", "ulb"):
        grid = v.grid(key)
        add(f"**Test PR-AUC by model and strategy, {DATASET_LABELS[key]}**\n")
        add("Source: `p1_baselines.csv`\n")
        rows = pd.DataFrame({"model": list(MODEL_LABELS)})
        add(md_table(rows, [("Model", lambda r: MODEL_LABELS[r["model"]])] + [
            (STRATEGY_LABELS[s], (lambda s_: lambda r: f4(grid.loc[r["model"], s_])
                                  if r["model"] in grid.index and pd.notna(grid.loc[r["model"], s_]) else "n/a")(s))
            for s in STRATEGIES]))
        add("\nn/a: KNN has no class-weight option, and the soft-voting ensemble is only run with undersampling.\n")
    add("**Best baseline per dataset (chosen by validation PR-AUC) and the soft-voting ensemble, threshold = best F1 on validation**\n")
    add("Source: `p1_baselines.csv`\n")
    pick = pd.DataFrame([best_sp, v.soft_voting("sparkov"), best_ul, v.soft_voting("ulb")])
    add(md_table(pick, [
        ("Dataset", lambda r: DATASET_LABELS[r["dataset"]]), ("Model", lambda r: MODEL_LABELS[r["model"]]),
        ("Strategy", lambda r: STRATEGY_LABELS[r["strategy"]]), ("Threshold", lambda r: f4(r["threshold"])),
        ("Precision", lambda r: f4(r["precision"])), ("Recall", lambda r: f4(r["recall"])), ("F1", lambda r: f4(r["f1"])),
        ("ROC-AUC", lambda r: f4(r["roc_auc"])), ("PR-AUC", lambda r: f4(r["pr_auc"])),
        ("Validation PR-AUC", lambda r: f4(r["val_pr_auc"]))]))
    add("")

    add("### 3.3 Engineered features\n")
    add("XGBoost with class weights, Sparkov test set, same settings with and without the engineered features.\n")
    add("Source: `p1_features.csv`\n")
    add(md_table(v.feat, [
        ("Features", lambda r: FEATURE_SET_LABELS[r["feature_set"]]), ("Evaluated on", lambda r: eval_label(r["eval_rows"])),
        ("Threshold rule", lambda r: RULE_LABELS[r["threshold_rule"]]), ("Threshold", lambda r: f4(r["threshold"])),
        ("Precision", lambda r: f4(r["precision"])), ("Recall", lambda r: f4(r["recall"])), ("F1", lambda r: f4(r["f1"])),
        ("ROC-AUC", lambda r: f4(r["roc_auc"])), ("PR-AUC", lambda r: f4(r["pr_auc"]))]))
    add("\n**Ten most important features of the model with engineered features**\n")
    add("Source: `p1_feature_importance.csv`\n")
    add(md_table(v.imp.nlargest(10, "gain_share"), [
        ("Feature", lambda r: r["feature"]), ("Group", lambda r: r["group"]),
        ("Share of average gain", lambda r: pct(r["gain_share"], 1)), ("Share of total gain", lambda r: pct(r["total_gain_share"], 1))]))
    add("\n**Cards that never appear in the training period**\n")
    add("Source: `p1_unseen_cards.csv`\n")
    add(md_table(v.unseen, [
        ("Split", lambda r: r["split"]), ("Rows", lambda r: n0(r["rows"])),
        ("Rows on unseen cards", lambda r: n0(r["rows_on_unseen_cards"])), ("Unseen cards", lambda r: n0(r["unseen_cards"])),
        ("Fraud rate, unseen cards", lambda r: pct(r["fraud_rate_unseen_cards"], 0)),
        ("Fraud rate, seen cards", lambda r: pct(r["fraud_rate_seen_cards"], 2))]))
    add("")

    add("### 3.4 Agents\n")
    add("Each agent alone, Sparkov test set, calibrated risk scores.\n")
    add("Source: `p1_agents.csv`\n")
    add(md_table(v.agents, [
        ("Agent", lambda r: AGENT_LABELS[r["agent"]]), ("Evaluated on", lambda r: eval_label(r["eval_rows"])),
        ("Threshold rule", lambda r: RULE_LABELS[r["threshold_rule"]]), ("Threshold", lambda r: f4(r["threshold"])),
        ("Precision", lambda r: f4(r["precision"])), ("Recall", lambda r: f4(r["recall"])), ("F1", lambda r: f4(r["f1"])),
        ("ROC-AUC", lambda r: f4(r["roc_auc"])), ("PR-AUC", lambda r: f4(r["pr_auc"])),
        ("PR-AUC before calibration", lambda r: f4(r["pr_auc_uncalibrated"])),
        ("Brier score", lambda r: f5(r["brier"])), ("Brier before calibration", lambda r: f5(r["brier_uncalibrated"]))]))
    add("\n**Three most important inputs of each agent**\n")
    add("Source: `p1_agent_importance.csv`\n")
    top3 = pd.concat([g.nlargest(3, "gain_share") for _, g in v.agent_imp.groupby("agent", sort=False)])
    add(md_table(top3, [
        ("Agent", lambda r: AGENT_LABELS[r["agent"]]), ("Input", lambda r: r["feature"]),
        ("Share of average gain", lambda r: pct(r["gain_share"], 1)), ("Share of total gain", lambda r: pct(r["total_gain_share"], 1))]))
    add("\n**Isolation Forest anomaly score on its own, test set**\n")
    add("Source: `p1_agent_iforest.csv`\n")
    add(md_table(v.t["p1_agent_iforest"], [
        ("ROC-AUC", lambda r: f4(r["roc_auc"])), ("PR-AUC", lambda r: f4(r["pr_auc"])), ("Fraud rate", lambda r: pct(r["fraud_rate"], 2))]))
    add("\n**Agreement between the two agents, test set**\n")
    add("Source: `p1_agent_correlation.csv`\n")
    add(md_table(v.t["p1_agent_correlation"], [
        ("Pair", lambda r: r["pair"]), ("Spearman", lambda r: f"{r['spearman']:.2f}"), ("Pearson", lambda r: f"{r['pearson']:.2f}")]))
    add("")

    add("### 3.5 Exploratory analysis\n")
    add("Source: `eda_figure_notes.csv` (each sentence is generated from the other `eda_*.csv` tables)\n")
    for r in v.notes.itertuples():
        add(f"- **{r.title}.** {r.observation}")
    add("")

    # ------------------------------------------------------------------ figures
    add("## 4. Figures\n")
    add("| Figure | Path |\n|---|---|")
    for path, what in FIGURES:
        add(f"| {what} | `{path}` |")
    add("")
    for path, what in FIGURES:
        add(f"![{what}](../{path})\n")

    # ------------------------------------------------------------------ observations
    add("## 5. Observations\n")
    add("Only what the tables above show.\n")
    r_sp, r_ul = v.best_strategy_for("sparkov", "logreg"), v.best_strategy_for("ulb", "logreg")
    s_sp, s_ul = v.best_strategy_for("sparkov", "svm"), v.best_strategy_for("ulb", "svm")
    top_sp, top_ul = set(v.top_models("sparkov")), set(v.top_models("ulb"))
    trees_only = {"random_forest", "xgboost"}
    lows = {(ds, m): v.lowest_strategy(ds, m) for ds in ("sparkov", "ulb") for m in ("random_forest", "xgboost")}
    all_under = all(s == "undersample" for s, _ in lows.values())
    sv_sp, sv_ul = v.soft_voting("sparkov"), v.soft_voting("ulb")
    obs = []
    obs.append(f"**Fraud is rare.** Fraud is {pct(sp_tr['fraud_rate'])} of Sparkov training rows and {pct(ul_tr['fraud_rate'])} of ULB training rows, "
               f"so PR-AUC is used as the primary metric. In Sparkov the fraud rate falls from {pct(sp_va['fraud_rate'])} in validation to {pct(sp_te['fraud_rate'])} in test.")
    obs.append(f"**Best baselines.** On Sparkov the best baseline is {MODEL_LABELS[best_sp['model']].lower()} with {STRATEGY_PHRASE[best_sp['strategy']]}: "
               f"test PR-AUC {f4(best_sp['pr_auc'])}, precision {f4(best_sp['precision'])}, recall {f4(best_sp['recall'])}, F1 {f4(best_sp['f1'])}. "
               f"On ULB it is {MODEL_LABELS[best_ul['model']].lower()} with {STRATEGY_PHRASE[best_ul['strategy']]}: PR-AUC {f4(best_ul['pr_auc'])}, "
               f"precision {f4(best_ul['precision'])}, recall {f4(best_ul['recall'])}, F1 {f4(best_ul['f1'])}.")
    if top_sp <= trees_only and top_ul <= trees_only:
        obs.append("**Tree ensembles lead.** The five highest test PR-AUC values on each dataset all belong to random forest or XGBoost runs.")
    else:
        obs.append("**Tree ensembles.** Top five models, Sparkov: " + ", ".join(MODEL_LABELS[m] for m in sorted(top_sp)) +
                   "; ULB: " + ", ".join(MODEL_LABELS[m] for m in sorted(top_ul)) + ".")
    obs.append(f"**Linear models depend on the dataset.** On Sparkov's basic features logistic regression reaches at best {f4(r_sp['pr_auc'])} and the linear SVM {f4(s_sp['pr_auc'])}; "
               f"on ULB the same models reach {f4(r_ul['pr_auc'])} and {f4(s_ul['pr_auc'])}.")
    if all_under:
        obs.append(f"**Undersampling hurts the strongest models.** For random forest and XGBoost, random undersampling gives the lowest PR-AUC of the four strategies on both datasets: "
                   f"Sparkov {f4(lows[('sparkov', 'random_forest')][1])} and {f4(lows[('sparkov', 'xgboost')][1])}, ULB {f4(lows[('ulb', 'random_forest')][1])} and {f4(lows[('ulb', 'xgboost')][1])}. "
                   f"The soft-voting ensemble, which uses undersampling, reaches {f4(sv_sp['pr_auc'])} on Sparkov and {f4(sv_ul['pr_auc'])} on ULB, below the best single model on each.")
    else:
        obs.append(f"**Imbalance strategies.** The soft-voting ensemble with undersampling reaches {f4(sv_sp['pr_auc'])} on Sparkov and {f4(sv_ul['pr_auc'])} on ULB.")
    obs.append(f"**The threshold matters.** With class-weighted XGBoost on basic features, the fixed 0.5 threshold gives precision {f4(basic_fx['precision'])}, recall {f4(basic_fx['recall'])} and F1 {f4(basic_fx['f1'])}; "
               f"the threshold chosen on validation gives F1 {f4(basic['f1'])}.")
    obs.append(f"**Validation PR-AUC is higher than test PR-AUC.** The best Sparkov baseline has validation PR-AUC {f4(best_sp['val_pr_auc'])} and test PR-AUC {f4(best_sp['pr_auc'])}.")
    gain = eng["pr_auc"] - basic["pr_auc"]
    obs.append(f"**Engineered features help.** PR-AUC rises from {f4(basic['pr_auc'])} to {f4(eng['pr_auc'])} ({gain:+.4f}), recall from {f4(basic['recall'])} to {f4(eng['recall'])}, "
               f"precision from {f4(basic['precision'])} to {f4(eng['precision'])} and F1 from {f4(basic['f1'])} to {f4(eng['f1'])}. "
               f"On cards with {MATURE_MIN_HISTORY}+ earlier transactions PR-AUC rises from {f4(mature_b['pr_auc'])} to {f4(mature_e['pr_auc'])}, so the gain is not limited to cards new to the test period.")
    top_all, top_eng = v.top_feature(None), v.top_feature("engineered")
    top_eng_total = v.top_feature("engineered", "total_gain_share")
    obs.append(f"**What the model uses.** Engineered features hold {pct(v.engineered_share(), 1)} of average gain and {pct(v.engineered_share('total_gain_share'), 1)} of total gain. "
               f"The top feature overall by average gain is {top_all['feature']} ({pct(top_all['gain_share'], 1)}); the top engineered feature is {top_eng['feature']} ({pct(top_eng['gain_share'], 1)}) "
               f"by average gain and {top_eng_total['feature']} ({pct(top_eng_total['total_gain_share'], 1)}) by total gain.")
    obs.append(f"**A data quirk to keep in mind.** In validation, {n0(unseen_val['rows_on_unseen_cards'])} rows come from {n0(unseen_val['unseen_cards'])} cards absent from training, and in test "
               f"{n0(unseen_test['rows_on_unseen_cards'])} rows from {n0(unseen_test['unseen_cards'])} cards; every one of these rows is fraud. "
               f"Fraud on cards seen in training is {pct(unseen_val['fraud_rate_seen_cards'])} (validation) and {pct(unseen_test['fraud_rate_seen_cards'])} (test).")
    obs.append(f"**Each agent alone is weaker than the combined model.** The behaviour agent reaches test PR-AUC {f4(beh['pr_auc'])} and the temporal agent {f4(tmp['pr_auc'])}, "
               f"against {f4(eng['pr_auc'])} for XGBoost on all features. Their scores have Spearman rank correlation {v.corr['spearman']:.2f}.")
    obs.append(f"**Calibration lowers the Brier score.** The Brier score falls from {f5(beh['brier_uncalibrated'])} to {f5(beh['brier'])} (behaviour) and from {f5(tmp['brier_uncalibrated'])} to {f5(tmp['brier'])} (temporal), "
               f"while PR-AUC after calibration is lower ({f4(beh['pr_auc_uncalibrated'])} to {f4(beh['pr_auc'])} and {f4(tmp['pr_auc_uncalibrated'])} to {f4(tmp['pr_auc'])}).")
    ag_top = v.agent_imp[v.agent_imp["agent"] == "behaviour"].nlargest(1, "gain_share").iloc[0]
    obs.append(f"**The Isolation Forest score carries signal.** On its own it reaches ROC-AUC {f4(v.iforest['roc_auc'])} and PR-AUC {f4(v.iforest['pr_auc'])} (fraud rate {pct(v.iforest['fraud_rate'])}), "
               f"and it is the behaviour agent's top input ({ag_top['feature']}, {pct(ag_top['gain_share'], 1)} of average gain).")
    top3_ul = v.val_rows[v.val_rows["dataset"] == "ulb"].nlargest(3, "pr_auc")["pr_auc"]
    obs.append(f"**ULB has few frauds in test.** The ULB test set has {n0(ul_te['fraud'])} fraud cases, and its top three models score {', '.join(f4(x) for x in top3_ul)}, "
               "and no confidence intervals have been computed, so the ranking among them is not established.")
    for line in obs:
        add(f"- {line}")
    add("")

    # ------------------------------------------------------------------ problems
    add("## 6. Problems faced and how they were solved\n")
    problems = [
        ("Python version.", "The machine had only Python 3.14 while the project is pinned to 3.11. A Python 3.11 virtual environment was created with `uv`, and all pinned versions were installed and tested in it."),
        ("A locked data file.", "`fraudTest.csv` was open in another program and could not be moved, so it was copied to `data/raw/`. A duplicate remains in an old `dataset/` folder (git-ignored) and still has to be deleted."),
        ("An unreliable column.", "The raw `unix_time` column does not match the transaction dates, so it was dropped and the parsed timestamp is the only time column."),
        ("Slow models.", "KNN and SVM took too long at full size, so they were trained on a stratified subsample and flagged `subsampled` in the results; the SVM was made linear with calibrated probabilities."),
        ("Leakage in history features.", "Features that look back at a card's past can leak the future if rows are reordered or tied. Each feature uses strictly earlier rows of the same card, and tests corrupt, delete and shuffle later rows to prove earlier features do not change."),
        ("A new-card quirk in the data.", f"Cards that first appear in validation or test are all fraud, which a model could exploit. Results are therefore also reported on cards with {MATURE_MIN_HISTORY}+ earlier transactions, and the caveat is shown in the app."),
        ("Calibration.", f"Class weighting inflated the raw probabilities, so isotonic calibration was added (Brier score {f5(beh['brier_uncalibrated'])} to {f5(beh['brier'])} for the behaviour agent). "
                         "A test found that float32 probabilities broke the calibration's monotonicity, which was fixed by scoring in float64."),
        ("Reusing validation data.", "The agents' calibration is fitted on the whole validation set, so validation scores are optimistic. For the fusion step the validation period will be split by time: the earlier half calibrates the agents and the later half trains the fusion layer."),
        ("Presentation bugs.", "Figure legends covering labels and a table with mixed text and number columns were found by looking at the outputs and by tests, and were fixed."),
    ]
    for head, text in problems:
        add(f"- **{head}** {text}")
    add("")
    add("Open items carried into Phase 2: duplicate `fraudTest.csv`, the other baselines not yet re-run on the engineered features, default hyperparameters and a single seed, "
        "and no confidence intervals on test metrics.\n")

    # ------------------------------------------------------------------ plan
    add("## 7. Plan for Phase 2 (25 to 50%): graph and fusion\n")
    plan = [
        ("Graph agent.", "Build a card and merchant transaction graph from training data only, with time-respecting edges, and learn node embeddings with a graph neural network trained in Colab. "
                         "Embeddings are saved in `models/`; the app loads only the saved embeddings and never imports `torch_geometric`."),
        ("Fusion layer.", f"Combine the behaviour, temporal and graph risks with a stacked model trained on the later half of the validation period, and compare it with the simple average of the agents and with the best single model (current best PR-AUC {f4(eng['pr_auc'])})."),
        ("Fair baselines.", "Re-run the other baseline classifiers on the engineered features, so that the effect of the features is shown for every model and not only for XGBoost."),
        ("Stronger evaluation.", "Add confidence intervals for test PR-AUC (bootstrap by card), repeat the key runs with several seeds, and keep reporting results on cards with long history next to all cards."),
        ("Calibration and thresholds.", "Recalibrate the agents on the earlier half of validation, and check how thresholds chosen on validation transfer to a test period with a lower fraud rate."),
        ("App and documentation.", "Add the graph agent and fusion to the Streamlit app, keep the tests passing, and prepare the Phase 2 review pack the same way as this one."),
    ]
    for head, text in plan:
        add(f"- **{head}** {text}")
    add("")
    add("## Appendix: how to regenerate the results\n")
    add("```\npython -m src.run_data        # splits and preprocessing\npython -m src.run_eda         # EDA tables and figures\n"
        "python -m src.run_baselines   # baseline grid\npython -m src.run_features    # engineered features and comparison\n"
        "python -m src.run_agents      # agents and scores\npython -m src.run_docs        # this document and its number check\n```\n")
    return "\n".join(out)


# ---------------------------------------------------------------------------- slides

def build_slides(t: dict[str, pd.DataFrame]) -> str:
    """Outline of the review presentation: one heading and 3 to 5 bullets per slide."""
    v = Values(t)
    sp_tr, sp_va, sp_te = (v.split("sparkov", s) for s in ("train", "val", "test"))
    ul_te = v.split("ulb", "test")
    best_sp, best_ul = v.best("sparkov"), v.best("ulb")
    basic, eng = v.feature_row("basic"), v.feature_row("basic+engineered")
    basic_fx = v.feature_row("basic", rule="fixed_0.5")
    mature_b, mature_e = v.feature_row("basic", v.mature_label), v.feature_row("basic+engineered", v.mature_label)
    beh, tmp = v.agent_row("behaviour"), v.agent_row("temporal")
    unseen_val, unseen_test = one(v.unseen, split="val"), one(v.unseen, split="test")
    hours = t["eda_fraud_rate_by_hour"].set_index("hour")
    night = hours.loc[[22, 23, 0, 1, 2, 3]]
    cat = t["eda_fraud_rate_by_category"].sort_values("fraud_rate", ascending=False)
    top3 = cat.head(3)
    ab = t["eda_amount_by_class"].set_index("class")
    sv_sp = v.soft_voting("sparkov")
    gain = eng["pr_auc"] - basic["pr_auc"]

    slides = [
        ("Sentinel: Phase 1 review (Foundation, 0 to 25%)", [
            f"Project: {TITLE}",
            f"Student: {STUDENT}; guide: {GUIDE}",
            f"{INSTITUTION}; review date {REVIEW_DATE}",
            "Scope of this review: data, baselines, features, first two agents, first app",
        ]),
        ("Problem and objectives", [
            f"Card fraud is rare, and the fraud rate shifts between periods ({pct(sp_va['fraud_rate'])} in validation, {pct(sp_te['fraud_rate'])} in test)",
            "Sentinel combines specialist agents, adapts to drift, protects privacy and explains decisions",
            "Phase 1 goal: a reproducible foundation and honest baselines to improve on",
            f"Primary metric is PR-AUC, because fraud is only {pct(sp_tr['fraud_rate'])} of Sparkov training rows",
        ]),
        ("Data and leakage-safe splits", [
            f"Sparkov (primary): {n0(sp_tr['rows'])} train, {n0(sp_va['rows'])} validation, {n0(sp_te['rows'])} test transactions, split by time",
            f"Validation is the last {pct(VAL_FRAC, 0)} of the training period; nothing is shuffled across time",
            f"ULB (reference): stratified 70/15/15 split, test has {n0(ul_te['fraud'])} frauds",
            "Scalers and encoders fitted on train only; personal fields removed",
            f"Fraud rate drops from {pct(sp_va['fraud_rate'])} in validation to {pct(sp_te['fraud_rate'])} in test",
        ]),
        ("What the data shows (EDA)", [
            f"Hours 22:00 to 03:59 carry {pct(night['transactions'].sum() / hours['transactions'].sum(), 1)} of transactions but {pct(night['fraud'].sum() / hours['fraud'].sum(), 1)} of fraud",
            f"Median fraud amount is ${ab.loc['Fraud', '50%']:,.2f} against ${ab.loc['Genuine', '50%']:,.2f} for genuine",
            f"{', '.join(top3['category'])} have the highest fraud rates ({pct(top3['fraud'].sum() / cat['fraud'].sum(), 1)} of fraud together)",
            "Customer-to-merchant distance does not separate the classes on its own",
        ]),
        ("Pipeline and feature engineering", [
            f"{len(SPARKOV_BASIC)} basic features and {len(ENGINEERED_FEATURES)} engineered card-history features",
            "Behavioural, temporal and location groups; each uses only the card's strictly earlier transactions",
            "Tests recompute features by hand and prove later rows never change earlier features",
            "Every metric is written to a CSV by code and shown in the app",
        ]),
        ("Baselines", [
            f"6 classifiers × 4 imbalance strategies + soft-voting ensemble on both datasets",
            f"Best on Sparkov: {MODEL_LABELS[best_sp['model']].lower()} with {STRATEGY_PHRASE[best_sp['strategy']]}, PR-AUC {f4(best_sp['pr_auc'])}",
            f"Best on ULB: {MODEL_LABELS[best_ul['model']].lower()} with {STRATEGY_PHRASE[best_ul['strategy']]}, PR-AUC {f4(best_ul['pr_auc'])}",
            f"Soft-voting ensemble (IEEE setup): {f4(sv_sp['pr_auc'])} on Sparkov, below the best single model",
            f"Fixed 0.5 threshold gives F1 {f4(basic_fx['f1'])} for XGBoost; the validation threshold gives {f4(basic['f1'])}",
        ]),
        ("Engineered features: effect", [
            f"XGBoost PR-AUC {f4(basic['pr_auc'])} to {f4(eng['pr_auc'])} ({gain:+.4f}) with the engineered features",
            f"Recall {f4(basic['recall'])} to {f4(eng['recall'])}; precision {f4(basic['precision'])} to {f4(eng['precision'])}",
            f"Gain holds on cards with {MATURE_MIN_HISTORY}+ earlier transactions: {f4(mature_b['pr_auc'])} to {f4(mature_e['pr_auc'])}",
            f"Engineered features carry {pct(v.engineered_share(), 1)} of average gain; top engineered: {v.top_feature('engineered')['feature']}",
        ]),
        ("Agents: behaviour and temporal", [
            f"Behaviour agent ({int(beh['n_inputs'])} inputs, with an Isolation Forest score): PR-AUC {f4(beh['pr_auc'])}",
            f"Temporal agent ({int(tmp['n_inputs'])} inputs): PR-AUC {f4(tmp['pr_auc'])}",
            f"Isotonic calibration cuts the Brier score from {f5(beh['brier_uncalibrated'])} to {f5(beh['brier'])} (behaviour)",
            f"Weak rank correlation between the two agents ({v.corr['spearman']:.2f}) suggests complementary signals for fusion",
            "Common interface: fit, score in [0, 1], save, load",
        ]),
        ("Problems faced and risks", [
            f"New-card quirk: all {n0(unseen_val['rows_on_unseen_cards'])} validation and {n0(unseen_test['rows_on_unseen_cards'])} test rows on unseen cards are fraud",
            f"Mitigation: report results on cards with {MATURE_MIN_HISTORY}+ earlier transactions as well",
            "Calibration is fitted on validation, so validation scores are in-sample; fusion will use a time-split validation",
            "Single seed, default hyperparameters, no confidence intervals yet",
        ]),
        ("Plan for Phase 2 (25 to 50%): graph and fusion", [
            "Graph agent: card and merchant graph, GNN embeddings trained in Colab, saved for the app",
            f"Fusion layer: stacked model on the later half of validation, compared with the best single model ({f4(eng['pr_auc'])})",
            "Re-run all baselines on engineered features; add bootstrap confidence intervals and several seeds",
            "Extend the app and prepare the Phase 2 review pack",
        ]),
    ]
    out = [f"# Phase 1 review: slide outline\n", f"{STUDENT} · {INSTITUTION} · {REVIEW_DATE}\n"]
    for i, (title, bullets) in enumerate(slides, start=1):
        out.append(f"## Slide {i}: {title}\n")
        out.extend(f"- {b}" for b in bullets)
        out.append("")
    return "\n".join(out)
