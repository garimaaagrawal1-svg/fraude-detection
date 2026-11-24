"""Shared result figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.evaluation.eda import TEXT_SECONDARY, apply_style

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

