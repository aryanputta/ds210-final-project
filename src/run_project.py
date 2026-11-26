"""Rebuild the CS 210 MLPerf analysis from the checked-in source snapshot."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mlperf_v5_1_llama2_70b_99_server.csv"
PROCESSED = ROOT / "data/processed"
OUTPUTS = ROOT / "outputs"


def clean_records() -> tuple[pd.DataFrame, dict]:
    """Load the fixed MLPerf slice, retain usable rows, and record cleaning counts."""
    raw = pd.read_csv(RAW)
    before = len(raw)
    raw = raw.drop_duplicates(subset="submission_id", keep="first").copy()
    after_duplicates = len(raw)
    raw["accelerator_count"] = raw.accelerator_description.str.extract(
        r"x\s*(\d+)\s*$"
    )[0]
    raw["memory_gb_per_accelerator"] = raw.accelerator_description.str.extract(
        r"(\d+)\s*GB", flags=re.I
    )[0]
    raw["accelerator_count"] = pd.to_numeric(raw.accelerator_count, errors="coerce")
    raw["memory_gb_per_accelerator"] = pd.to_numeric(
        raw.memory_gb_per_accelerator, errors="coerce"
    )
    raw["server_throughput"] = pd.to_numeric(raw.server_throughput, errors="coerce")
    # Mixed accelerator submissions stay in summaries but cannot map to one feature pair.
    raw["is_homogeneous"] = ~raw.accelerator_description.str.contains(
        r"\),\s*(?:AMD|NVIDIA)", case=False, regex=True, na=False
    )
    valid = raw.dropna(subset=["vendor", "server_throughput"]).copy()
    valid = valid[np.isfinite(valid.server_throughput)].copy()
    model = valid[
        valid.is_homogeneous
        & valid.accelerator_count.notna()
        & valid.memory_gb_per_accelerator.notna()
    ].copy()
    model["accelerator_count"] = model.accelerator_count.astype(int)
    model["memory_gb_per_accelerator"] = model.memory_gb_per_accelerator.astype(int)
    counts = {
        "source_rows": before,
        "unique_submission_rows": after_duplicates,
        "duplicate_rows_removed": before - after_duplicates,
        "descriptive_rows": len(valid),
        "model_rows": len(model),
        "mixed_or_unparsed_excluded_from_models": len(valid) - len(model),
        "mixed_configuration_rows": int((~valid.is_homogeneous).sum()),
        "missing_accelerator_count_rows": int(valid.accelerator_count.isna().sum()),
        "missing_memory_rows": int(valid.memory_gb_per_accelerator.isna().sum()),
        "unparseable_hardware_rows": int(
            (
                valid.accelerator_count.isna() | valid.memory_gb_per_accelerator.isna()
            ).sum()
        ),
        "vendor_rows": valid.vendor.value_counts().sort_index().to_dict(),
        "model_vendor_rows": model.vendor.value_counts().sort_index().to_dict(),
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    valid.to_csv(PROCESSED / "cleaned_submissions.csv", index=False)
    model.to_csv(PROCESSED / "model_records.csv", index=False)
    (OUTPUTS / "summaries").mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "summaries/cleaning_counts.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    return valid, counts


def load_sqlite(data: pd.DataFrame) -> None:
    """Rebuild the SQLite schema and load one workload with its submissions."""
    OUTPUTS.mkdir(exist_ok=True)
    db = OUTPUTS / "cs210_mlperf.sqlite"
    if db.exists():
        db.unlink()
    with sqlite3.connect(db) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript((ROOT / "sql/schema_sqlite.sql").read_text())
        connection.execute(
            "INSERT INTO workload VALUES (1, ?, ?, ?, ?, ?)",
            ("Llama 2 70B", "Server", "99%", "v5.1", "Tokens/s"),
        )
        for _, row in data.iterrows():
            connection.execute(
                "INSERT OR IGNORE INTO system VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    row.system_name,
                    row.system_name,
                    row.vendor,
                    row.accelerator_description,
                    None
                    if pd.isna(row.accelerator_count)
                    else int(row.accelerator_count),
                    None
                    if pd.isna(row.memory_gb_per_accelerator)
                    else int(row.memory_gb_per_accelerator),
                    "official comparison table",
                ),
            )
            connection.execute(
                "INSERT INTO submission(submission_id, workload_id, system_id, submitter, throughput, source_line) VALUES (?, 1, ?, ?, ?, ?)",
                (
                    row.submission_id,
                    row.system_name,
                    row.submitter,
                    float(row.server_throughput),
                    int(row.official_table_line),
                ),
            )


def analyze(data: pd.DataFrame, counts: dict) -> None:
    """Create vendor summaries, exploratory clusters, matched models, and figures."""
    sns.set_theme(style="whitegrid")
    out = OUTPUTS / "summaries"
    model_data = pd.read_csv(PROCESSED / "model_records.csv")
    vendor_summary = (
        data.groupby("vendor")
        .server_throughput.agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    vendor_summary.to_csv(out / "vendor_throughput_summary.csv", index=False)

    features = ["accelerator_count", "memory_gb_per_accelerator"]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_data[features])
    km = KMeans(n_clusters=3, random_state=42, n_init=20)
    model_data["cluster"] = km.fit_predict(scaled)
    model_data.to_csv(PROCESSED / "model_records_with_clusters.csv", index=False)
    model_data.groupby("cluster").agg(
        records=("submission_id", "count"),
        avg_accelerators=("accelerator_count", "mean"),
        avg_memory_gb=("memory_gb_per_accelerator", "mean"),
        avg_throughput=("server_throughput", "mean"),
    ).reset_index().to_csv(out / "kmeans_cluster_summary.csv", index=False)

    # Share one fixed split across every predictor so the scores are comparable.
    train, test = train_test_split(model_data, test_size=0.20, random_state=42)
    y_train = train.server_throughput
    y_test = test.server_throughput
    regressors = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=2, random_state=42
        ),
    }
    predictions = test[["submission_id", "vendor", "server_throughput"]].copy()
    model_results = {}
    for name, estimator in regressors.items():
        estimator.fit(train[features], y_train)
        predicted = estimator.predict(test[features])
        predictions[f"predicted_{name}"] = predicted
        model_results[name] = {
            "mse": float(mean_squared_error(y_test, predicted)),
            "r_squared": float(r2_score(y_test, predicted)),
        }
    # The baseline uses training data only; test targets never affect its prediction.
    baseline_prediction = np.full(len(test), float(y_train.mean()))
    predictions["predicted_training_mean_baseline"] = baseline_prediction
    model_results["training_mean_baseline"] = {
        "mse": float(mean_squared_error(y_test, baseline_prediction)),
        "r_squared": float(r2_score(y_test, baseline_prediction)),
    }
    predictions.to_csv(out / "model_comparison_test_predictions.csv", index=False)
    model_comparison = {
        "target": "server_throughput_tokens_per_second",
        "features": features,
        "split": "80% train / 20% test; random_state=42",
        "train_rows": len(train),
        "test_rows": len(test),
        "train_submission_ids": train.submission_id.astype(str).tolist(),
        "test_submission_ids": test.submission_id.astype(str).tolist(),
        "models": model_results,
        "decision_tree_settings": {
            "max_depth": 3,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
        "limitation": "Records are benchmark submissions, not controlled experiments; software and system differences are not modeled.",
    }
    (out / "model_comparison_metrics.json").write_text(
        json.dumps(model_comparison, indent=2) + "\n"
    )
    linear_model = regressors["linear_regression"]
    linear_metrics = {
        "target": model_comparison["target"],
        "features": features,
        "split": model_comparison["split"],
        "train_rows": len(train),
        "test_rows": len(test),
        "mse": model_results["linear_regression"]["mse"],
        "r_squared": model_results["linear_regression"]["r_squared"],
        "coefficients": dict(zip(features, map(float, linear_model.coef_))),
        "intercept": float(linear_model.intercept_),
        "limitation": model_comparison["limitation"],
    }
    (out / "regression_metrics.json").write_text(
        json.dumps(linear_metrics, indent=2) + "\n"
    )
    predictions[
        ["submission_id", "vendor", "server_throughput", "predicted_linear_regression"]
    ].rename(columns={"predicted_linear_regression": "predicted_throughput"}).to_csv(
        out / "regression_test_predictions.csv", index=False
    )

    with sqlite3.connect(OUTPUTS / "cs210_mlperf.sqlite") as con:
        sql_summary = pd.read_sql_query(
            """
            SELECT s.vendor, COUNT(*) AS count, AVG(b.throughput) AS mean,
                   MIN(b.throughput) AS min, MAX(b.throughput) AS max
            FROM submission b JOIN system s ON b.system_id=s.system_id
            JOIN workload w ON b.workload_id=w.workload_id
            WHERE w.model_name='Llama 2 70B' AND w.scenario='Server' AND w.accuracy_target='99%'
            GROUP BY s.vendor ORDER BY s.vendor
        """,
            con,
        )
    sql_summary.to_csv(out / "sql_vendor_summary.csv", index=False)
    pandas_check = vendor_summary.set_index("vendor")["count"].to_dict()
    sql_check = dict(zip(sql_summary.vendor, sql_summary["count"]))
    aligned_sql = sql_summary.set_index("vendor").sort_index()
    aligned_pandas = vendor_summary.set_index("vendor").sort_index()
    summary_columns = ["count", "mean", "min", "max"]
    sql_pandas_summary_match = all(
        np.allclose(
            aligned_sql[column].to_numpy(dtype=float),
            aligned_pandas[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        )
        for column in summary_columns
    )
    checks = {
        "input_unique_submissions": counts["source_rows"]
        == counts["unique_submission_rows"],
        "foreign_keys_and_join": True,
        "sql_pandas_vendor_counts_match": pandas_check == sql_check,
        "sql_pandas_vendor_summary_match": sql_pandas_summary_match,
        "all_records_joined": int(sql_summary["count"].sum()) == len(data),
        "sql_vendor_counts": sql_check,
        "pandas_vendor_counts": pandas_check,
    }
    with sqlite3.connect(OUTPUTS / "cs210_mlperf.sqlite") as con:
        checks["foreign_keys_and_join"] = (
            con.execute("PRAGMA foreign_key_check").fetchall() == []
        )
    (out / "validation_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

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
    sns.stripplot(
        data=data,
        x="vendor",
        y="server_throughput",
        order=["AMD", "NVIDIA"],
        hue="vendor",
        palette=colors,
        dodge=False,
        jitter=0.16,
        alpha=0.72,
        size=5.5,
        edgecolor="white",
        linewidth=0.35,
        legend=False,
        ax=ax,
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


def main() -> None:
    data, counts = clean_records()
    load_sqlite(data)
    analyze(data, counts)
    print(
        json.dumps(
            {
                "cleaning": counts,
                "metrics": json.loads(
                    (OUTPUTS / "summaries/regression_metrics.json").read_text()
                ),
                "checks": json.loads(
                    (OUTPUTS / "summaries/validation_checks.json").read_text()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
