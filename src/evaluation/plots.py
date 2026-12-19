"""Shared result figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from matplotlib.ticker import PercentFormatter

from src.evaluation.eda import TEXT_PRIMARY, TEXT_SECONDARY, apply_style

# Reference palette categorical slots 1-5 (light mode), assigned in fixed order.
SERIES_COLORS: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")


def plot_pr_curves(curves: list[tuple[str, np.ndarray, np.ndarray]], title: str) -> plt.Figure:
    """Precision-recall curves for up to 5 models. ``curves`` holds (label, y_true, scores)."""
    if len(curves) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} curves")
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for (label, y, s), color in zip(curves, SERIES_COLORS):
        p, r, _ = precision_recall_curve(y, s)
        ax.step(r, p, where="post", color=color, linewidth=2,
                label=f"{label} (test PR-AUC {average_precision_score(y, s):.3f})")
    prevalence = float(np.mean(curves[0][1]))
    ax.axhline(prevalence, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(0.01, prevalence + 0.01, f"no-skill (fraud rate {prevalence:.2%})", color=TEXT_SECONDARY,
            fontsize=9, va="bottom")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07), fontsize=9)
    fig.tight_layout()
    return fig


def plot_feature_importance(table, top: int = 20):
    """Horizontal bars of the ``top`` features by share of total gain; colour = feature group.

    ``table`` needs columns ``feature``, ``group`` ('basic' or 'engineered') and ``gain_share``.
    """
    from matplotlib.patches import Patch

    apply_style()
    t = table.nlargest(top, "gain_share").sort_values("gain_share")
    colors = {"basic": SERIES_COLORS[0], "engineered": SERIES_COLORS[1]}
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(t) + 1.6))
    ax.barh(t["feature"], t["gain_share"], color=[colors[g] for g in t["group"]], height=0.7)
    for y, v in enumerate(t["gain_share"]):
        ax.text(v + t["gain_share"].max() * 0.01, y, f"{v:.1%}", va="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xlim(0, t["gain_share"].max() * 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of total gain (average gain per split, normalised over all features)")
    ax.set_title(f"XGBoost feature importance, top {len(t)} (gain)")
    ax.legend(handles=[Patch(color=colors["basic"], label="Basic"),
                       Patch(color=colors["engineered"], label="Engineered")],
              loc="lower right")
    fig.tight_layout()
    return fig


def plot_ablation(table, highlight: str) -> plt.Figure:
    """Horizontal bars for an ablation: PR-AUC (with its confidence interval), recall at 80% precision, and F1.

    ``table`` needs ``label``, ``pr_auc``, ``ci_low``, ``ci_high``, ``recall_at_80_precision`` and ``f1``; rows are drawn in the
    order given (top first). The row whose ``label`` equals ``highlight`` is drawn in the second colour.
    """
    from matplotlib.patches import Patch

    apply_style()
    t = table.reset_index(drop=True)
    colors = [SERIES_COLORS[1] if lab == highlight else SERIES_COLORS[0] for lab in t["label"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.55 * len(t) + 2.2), sharey=True)
    panels = (("pr_auc", "PR-AUC (95% interval)"), ("recall_at_80_precision", "Recall at 80% precision"), ("f1", "F1 at the chosen threshold"))
    y = np.arange(len(t))[::-1]
    for ax, (col, title) in zip(axes, panels):
        ax.barh(y, t[col], color=colors, height=0.62)
        if col == "pr_auc":
            ax.errorbar(t[col], y, xerr=[t[col] - t["ci_low"], t["ci_high"] - t[col]], fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1.2, capsize=3)
        for i, value in enumerate(t[col]):
            right_end = t.loc[i, "ci_high"] if col == "pr_auc" else value  # keep the label clear of the whisker
            ax.text(right_end + 0.012, y[i], f"{value:.3f}", va="center", fontsize=9, color=TEXT_SECONDARY)
        ax.set_xlim(0, 1.12)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(t["label"])
    axes[1].legend(handles=[Patch(color=SERIES_COLORS[1], label="all three agents (Sentinel fusion)"), Patch(color=SERIES_COLORS[0], label="other combinations")],
                   loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=9)
    fig.suptitle("Ablation: fusion refitted on each combination of agents (test set)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_confusion_matrices(items: list[dict], suptitle: str) -> plt.Figure:
    """Grid of 2x2 confusion matrices. Each item has ``title``, ``tn``, ``fp``, ``fn``, ``tp`` and ``threshold``.

    Cells show the count and the share of the actual class; the colour follows that share, so the diagonal is dark when
    the model finds most frauds and rejects most genuine transactions.
    """
    from matplotlib.colors import LinearSegmentedColormap

    apply_style()
    cmap = LinearSegmentedColormap.from_list("share", ["#f4f8fd", "#86b6ef", "#256abf", "#0d366b"])
    cols = 2
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.9 * cols, 4.4 * rows), squeeze=False)
    for ax, item in zip(axes.ravel(), items):
        counts = np.array([[item["tn"], item["fp"]], [item["fn"], item["tp"]]], dtype=float)
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(counts[i, j]):,}\n{share[i, j]:.2%} of actual", ha="center", va="center", fontsize=10,
                        color="white" if share[i, j] > 0.5 else TEXT_PRIMARY)
        ax.set_xticks([0, 1], ["predicted genuine", "predicted fraud"])
        ax.set_yticks([0, 1], ["actual genuine", "actual fraud"], rotation=90, va="center")
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{item['title']}\nthreshold {item['threshold']:.4f}", fontsize=10.5)
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
