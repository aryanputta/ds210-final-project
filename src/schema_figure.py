"""Draw the implemented SQLite schema and its foreign-key links."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .paths import OUTPUTS


def draw_schema_figure(figdir) -> None:
    """Save the workload, system, and submission relationship diagram."""
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ink, muted, border = "#18324B", "#556575", "#C8D3DD"
    header, canvas, fk_fill = "#173B57", "#F5F8FA", "#FFF1CF"

    def draw_table(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        fields: list[tuple[str, str]],
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor=canvas,
                edgecolor=border,
                linewidth=1.1,
                zorder=3,
            )
        )
        header_h = 0.055
        ax.add_patch(
            plt.Rectangle(
                (x, y + h - header_h),
                w,
                header_h,
                facecolor=header,
                edgecolor=header,
                zorder=4,
            )
        )
        ax.text(
            x + 0.018,
            y + h - header_h / 2,
            title,
            color="white",
            ha="left",
            va="center",
            fontsize=9.2,
            weight="bold",
            zorder=5,
        )
        row_h = (h - header_h) / len(fields)
        for i, (field, key) in enumerate(fields):
            row_y = y + h - header_h - (i + 1) * row_h
            if key == "FK":
                ax.add_patch(
                    plt.Rectangle(
                        (x + 0.004, row_y),
                        w - 0.008,
                        row_h,
                        facecolor=fk_fill,
                        edgecolor="none",
                        zorder=3.5,
                    )
                )
            if i:
                ax.plot(
                    [x + 0.012, x + w - 0.012],
                    [row_y + row_h, row_y + row_h],
                    color="#E5EBF0",
                    linewidth=0.55,
                    zorder=4,
                )
            field_x = x + (0.036 if key == "FK" else 0.018)
            ax.text(
                field_x,
                row_y + row_h / 2,
                field,
                ha="left",
                va="center",
                color=ink,
                fontsize=7.8,
                family="monospace",
                zorder=5,
            )
            if key:
                ax.text(
                    x + w - 0.017,
                    row_y + row_h / 2,
                    key,
                    ha="right",
                    va="center",
                    color="#8B5B00" if key == "FK" else muted,
                    fontsize=6.8,
                    weight="bold",
                    zorder=5,
                )

    draw_table(
        0.04,
        0.58,
        0.38,
        0.33,
        "WORKLOAD",
        [
            ("workload_id", "PK"),
            ("model_name", ""),
            ("scenario", ""),
            ("accuracy_target", ""),
            ("source_release", ""),
            ("throughput_unit", ""),
        ],
    )
    draw_table(
        0.04,
        0.08,
        0.38,
        0.36,
        "SYSTEM",
        [
            ("system_id", "PK"),
            ("system_name", ""),
            ("vendor", ""),
            ("accelerator_description", ""),
            ("accelerator_count", ""),
            ("memory_gb_per_accelerator", ""),
            ("source_reference", ""),
        ],
    )
    draw_table(
        0.65,
        0.27,
        0.32,
        0.46,
        "SUBMISSION",
        [
            ("submission_id", "PK"),
            ("workload_id", "FK"),
            ("system_id", "FK"),
            ("submitter", ""),
            ("throughput", ""),
            ("source_line", ""),
        ],
    )
    # Route each source key directly to the matching highlighted FK row.
    ax.annotate(
        "",
        xy=(0.674, 0.574),
        xytext=(0.42, 0.75),
        zorder=8,
        arrowprops=dict(
            arrowstyle="-|>",
            color="#496A83",
            lw=1.55,
            connectionstyle="angle3,angleA=0,angleB=-90",
        ),
    )
    ax.annotate(
        "",
        xy=(0.674, 0.506),
        xytext=(0.42, 0.26),
        zorder=8,
        arrowprops=dict(
            arrowstyle="-|>",
            color="#496A83",
            lw=1.55,
            connectionstyle="angle3,angleA=0,angleB=90",
        ),
    )
    ax.text(
        0.53, 0.82, "workload_id", ha="center", va="center", color=muted, fontsize=7.5
    )
    ax.text(
        0.53, 0.18, "system_id", ha="center", va="center", color=muted, fontsize=7.5
    )
    ax.text(
        0.435,
        0.75,
        "1",
        ha="left",
        va="center",
        color=header,
        fontsize=7.2,
        weight="bold",
    )
    ax.text(
        0.615,
        0.574,
        "N",
        ha="right",
        va="center",
        color=header,
        fontsize=7.2,
        weight="bold",
    )
    ax.text(
        0.435,
        0.26,
        "1",
        ha="left",
        va="center",
        color=header,
        fontsize=7.2,
        weight="bold",
    )
    ax.text(
        0.615,
        0.506,
        "N",
        ha="right",
        va="center",
        color=header,
        fontsize=7.2,
        weight="bold",
    )
    ax.text(
        0.5,
        0.97,
        "Primary and foreign keys follow the implemented SQL schema",
        ha="center",
        va="center",
        color=ink,
        fontsize=10.2,
        weight="bold",
    )
    ax.text(
        0.5,
        0.025,
        "1-to-many links terminate at the highlighted FK fields. PK = primary key; FK = foreign key.",
        ha="center",
        va="center",
        color=muted,
        fontsize=7.5,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(
        figdir / "database_schema.png", dpi=240, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
