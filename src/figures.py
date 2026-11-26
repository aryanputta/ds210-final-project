"""Draw descriptive figures and the implemented SQL schema."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .paths import OUTPUTS
from .schema_figure import draw_schema_figure


def make_figures(data: pd.DataFrame, model_data: pd.DataFrame) -> None:
    """Save plots of source coverage, throughput, and the database schema."""
    figdir = OUTPUTS / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    colors = {"AMD": "#0072B2", "NVIDIA": "#D55E00"}
    sns.set_theme(style="ticks", context="paper", font_scale=1.12)

    # Show the actual observation counts and exactly where the modeling subset comes from.
    coverage = pd.DataFrame(
        [
            {"vendor": vendor, "stage": stage, "records": n}
            for vendor, total, retained in [
                (
                    "AMD",
                    int((data.vendor == "AMD").sum()),
                    int((model_data.vendor == "AMD").sum()),
                ),
                (
                    "NVIDIA",
                    int((data.vendor == "NVIDIA").sum()),
                    int((model_data.vendor == "NVIDIA").sum()),
                ),
            ]
            for stage, n in [
                ("Used in models", retained),
                ("Descriptive only", total - retained),
            ]
        ]
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    left = {"AMD": 0, "NVIDIA": 0}
    stage_colors = {"Used in models": "#3B6F8F", "Descriptive only": "#D9A441"}
    for stage in ["Used in models", "Descriptive only"]:
        vals = coverage[coverage.stage == stage].set_index("vendor").records
        for vendor in ["AMD", "NVIDIA"]:
            n = int(vals[vendor])
            ax.barh(
                vendor,
                n,
                left=left[vendor],
                color=stage_colors[stage],
                height=0.55,
                label=stage if vendor == "AMD" else None,
            )
            if n:
                ax.text(
                    left[vendor] + n / 2,
                    vendor,
                    str(n),
                    ha="center",
                    va="center",
                    color="white" if stage == "Used in models" else "#222222",
                    fontsize=10,
                    weight="bold",
                )
            left[vendor] += n
    for vendor, total in left.items():
        ax.text(
            total + 0.5, vendor, f"n={total}", va="center", fontsize=9, color="#333333"
        )
    ax.set(
        xlim=(0, max(left.values()) + 5),
        xlabel="Number of submissions",
        ylabel="",
        title="43 published submissions, with six excluded from modeling",
    )
    ax.legend(frameon=False, ncols=2, loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(figdir / "submission_coverage.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Preserve every point and show the median and interquartile range for context.
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sns.boxplot(
        data=data,
        x="vendor",
        y="server_throughput",
        order=["AMD", "NVIDIA"],
        hue="vendor",
        palette=colors,
        width=0.42,
        showfliers=False,
        legend=False,
        linewidth=1.2,
        ax=ax,
    )
    rng = np.random.default_rng(42)
    for position, vendor in enumerate(("AMD", "NVIDIA")):
        rates = data.loc[data.vendor == vendor, "server_throughput"].to_numpy()
        ax.scatter(
            position + rng.uniform(-0.16, 0.16, size=len(rates)),
            rates,
            color=colors[vendor],
            alpha=0.72,
            s=5.5**2,
            edgecolors="white",
            linewidths=0.35,
        )
    ax.set(
        xlabel="Accelerator vendor",
        ylabel="Reported throughput (Tokens/s)",
        title="Throughput varies widely within both vendor groups",
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.text(
        0.99,
        0.98,
        "Each dot is one submission; boxes show the middle 50%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#444444",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    sns.despine()
    fig.tight_layout()
    fig.savefig(
        figdir / "throughput_distribution_by_vendor.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)

    # Relate throughput to an observed hardware field on the 37 complete records.
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    markers = {"AMD": "o", "NVIDIA": "s"}
    for vendor, rows in model_data.groupby("vendor"):
        ax.scatter(
            rows.memory_gb_per_accelerator,
            rows.server_throughput,
            label=f"{vendor} (n={len(rows)})",
            c=colors[vendor],
            marker=markers[vendor],
            s=58,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.55,
        )
    ax.set(
        xlabel="Memory per accelerator (GB)",
        ylabel="Reported throughput (Tokens/s)",
        title="Per-accelerator memory does not determine throughput by itself",
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.99,
        0.98,
        "37 complete records; most list eight accelerators",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#444444",
    )
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    sns.despine()
    fig.tight_layout()
    fig.savefig(figdir / "throughput_by_memory.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    draw_schema_figure(figdir)
