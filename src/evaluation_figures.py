"""Plot repeated-split scores and same-feature throughput variation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .paths import FIGURES


def make_figures(repeated: pd.DataFrame, collision: pd.DataFrame) -> None:
    labels = {
        "linear_regression": "Linear",
        "decision_tree": "Tree",
        "knn_regression": "kNN",
        "training_mean_baseline": "Mean baseline",
    }
    plot = repeated.copy()
    plot["method"] = plot.method.map(labels)
    fig, ax = plt.subplots(figsize=(7.5, 4.1))
    sns.boxplot(
        data=plot,
        x="method",
        y="mse",
        order=list(labels.values()),
        color="#8cb6c5",
        showfliers=True,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="",
        ylabel="Test MSE (log scale; reported throughput squared)",
        title="The winner changes across 50 shared train/test splits",
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "repeated_model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    display = collision.sort_values("range", ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for pos, row in enumerate(display.itertuples(index=False)):
        ax.plot(
            [row.minimum, row.maximum],
            [pos, pos],
            color="#346b88",
            linewidth=4,
            solid_capstyle="round",
        )
        ax.scatter(
            [row.minimum, row.maximum], [pos, pos], color="#173b57", s=24, zorder=3
        )
        ax.text(
            row.maximum, pos + 0.14, f"n={row.records}", fontsize=8, color="#333333"
        )
    ax.set_yticks(range(len(display)), display.hardware_combo)
    ax.set(
        xlabel="Reported throughput (Tokens/s)",
        ylabel="Accelerators x memory each",
        title="Identical hardware features can have different throughput",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "same_feature_throughput_range.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)
