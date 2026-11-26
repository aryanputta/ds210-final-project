"""Paired and hardware-held-out throughput evaluation on the real 37-row MLPerf slice."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/model_records.csv"
SUMMARIES = ROOT / "outputs/summaries"
FIGURES = ROOT / "outputs/figures"
FEATURES = ["accelerator_count", "memory_gb_per_accelerator"]
METHODS = [
    "linear_regression",
    "decision_tree",
    "knn_regression",
    "training_mean_baseline",
]
SEEDS = list(range(50))


def estimators() -> dict:
    """Create unfitted estimators for each split, with scaling inside the kNN pipeline."""
    return {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=2, random_state=42
        ),
        "knn_regression": make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance")
        ),
        "training_mean_baseline": DummyRegressor(strategy="mean"),
    }


def feature_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame[FEATURES[0]].astype(int).astype(str)
        + "x"
        + frame[FEATURES[1]].astype(int).astype(str)
        + "GB"
    )


def score_split(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[list[dict], pd.DataFrame]:
    """Fit all four methods on one shared split and return metrics and row predictions."""
    y_test = test.server_throughput.to_numpy(dtype=float)
    predictions = test[["submission_id", "server_throughput"] + FEATURES].copy()
    results = []
    for name, estimator in estimators().items():
        estimator.fit(train[FEATURES], train.server_throughput)
        predicted = estimator.predict(test[FEATURES])
        predictions[f"predicted_{name}"] = predicted
        results.append(
            {
                "method": name,
                "mse": float(mean_squared_error(y_test, predicted)),
                "r_squared": float(r2_score(y_test, predicted))
                if len(test) > 1
                else None,
            }
        )
    return results, predictions


def evaluate(data: pd.DataFrame) -> dict:
    if (
        data.submission_id.duplicated().any()
        or data[FEATURES + ["server_throughput"]].isna().any().any()
    ):
        raise ValueError("Expected distinct, complete model records")
    if len(data) != 37:
        raise ValueError("Expected the documented 37-row MLPerf modeling slice")
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    fixed_train, fixed_test = train_test_split(data, test_size=0.2, random_state=42)
    fixed_scores, fixed_predictions = score_split(fixed_train, fixed_test)
    fixed_predictions.to_csv(
        SUMMARIES / "four_method_fixed_test_predictions.csv", index=False
    )

    repeat_rows = []
    assignment_rows = []
    repeat_prediction_rows = []
    for seed in SEEDS:
        train, test = train_test_split(data, test_size=0.2, random_state=seed)
        assignment_rows.extend(
            {"seed": seed, "submission_id": submission_id, "role": role}
            for role, frame in (("train", train), ("test", test))
            for submission_id in frame.submission_id
        )
        scores, predictions = score_split(train, test)
        predictions.insert(0, "seed", seed)
        repeat_prediction_rows.append(predictions)
        unseen = int((~feature_key(test).isin(set(feature_key(train)))).sum())
        for score in scores:
            repeat_rows.append(
                {
                    "seed": seed,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "unseen_combo_test_rows": unseen,
                    **score,
                }
            )
    repeated = pd.DataFrame(repeat_rows)
    repeated.to_csv(SUMMARIES / "repeated_split_scores.csv", index=False)
    pd.concat(repeat_prediction_rows, ignore_index=True).to_csv(
        SUMMARIES / "repeated_split_predictions.csv", index=False
    )
    pd.DataFrame(assignment_rows).to_csv(
        SUMMARIES / "repeated_split_assignments.csv", index=False
    )
    repeat_summary = (
        repeated.groupby("method", sort=False)
        .agg(
            median_mse=("mse", "median"),
            q1_mse=("mse", lambda x: x.quantile(0.25)),
            q3_mse=("mse", lambda x: x.quantile(0.75)),
            median_r_squared=("r_squared", "median"),
            negative_r_squared_runs=("r_squared", lambda x: int((x < 0).sum())),
        )
        .reset_index()
    )
    winners = repeated.loc[repeated.groupby("seed").mse.idxmin()].method.value_counts()
    repeat_summary["lowest_mse_runs"] = (
        repeat_summary.method.map(winners).fillna(0).astype(int)
    )
    repeat_summary.to_csv(SUMMARIES / "repeated_split_summary.csv", index=False)

    data = data.copy()
    data["hardware_combo"] = feature_key(data)
    collision = (
        data.groupby("hardware_combo", sort=True)
        .agg(
            records=("submission_id", "count"),
            minimum=("server_throughput", "min"),
            maximum=("server_throughput", "max"),
            mean=("server_throughput", "mean"),
        )
        .reset_index()
    )
    collision["range"] = collision.maximum - collision.minimum
    collision.to_csv(SUMMARIES / "hardware_feature_collision.csv", index=False)

    held_out_rows = []
    for combo in sorted(data.hardware_combo.unique()):
        train = data[data.hardware_combo != combo]
        test = data[data.hardware_combo == combo]
        _, predicted = score_split(train, test)
        predicted.insert(0, "held_out_hardware_combo", combo)
        held_out_rows.append(predicted)
    held_out = pd.concat(held_out_rows, ignore_index=True)
    held_out.to_csv(SUMMARIES / "hardware_held_out_predictions.csv", index=False)
    held_out_scores = []
    for method in METHODS:
        actual = held_out.server_throughput
        predicted = held_out[f"predicted_{method}"]
        held_out_scores.append(
            {
                "method": method,
                "mse": float(mean_squared_error(actual, predicted)),
                "r_squared": float(r2_score(actual, predicted)),
            }
        )
    pd.DataFrame(held_out_scores).to_csv(
        SUMMARIES / "hardware_held_out_scores.csv", index=False
    )

    fixed = {
        row["method"]: {"mse": row["mse"], "r_squared": row["r_squared"]}
        for row in fixed_scores
    }
    receipt = {
        "source": "data/processed/model_records.csv, derived from the checked-in 43-row filtered MLPerf transcription",
        "source_authentication": "Official v5.1 JSON Git blob verified; all 43 selected rows match the local snapshot after two trailing-whitespace normalizations",
        "target_unit": "Tokens/s",
        "features": FEATURES,
        "methods": {
            "linear_regression": "Ordinary least squares",
            "decision_tree": "max_depth=3, min_samples_leaf=2, random_state=42",
            "knn_regression": "StandardScaler fitted on each training fold; 3 neighbors; distance weighting",
            "training_mean_baseline": "DummyRegressor(strategy=mean), training fold only",
        },
        "fixed_split": {
            "seed": 42,
            "train_rows": len(fixed_train),
            "test_rows": len(fixed_test),
            "train_ids": fixed_train.submission_id.tolist(),
            "test_ids": fixed_test.submission_id.tolist(),
            "test_hardware_combinations_seen_in_training": bool(
                set(feature_key(fixed_test)) <= set(feature_key(fixed_train))
            ),
            "scores": fixed,
        },
        "repeated_splits": {
            "seeds": SEEDS,
            "count": len(SEEDS),
            "same_rows_for_all_methods_per_seed": True,
            "splits_with_unseen_combo_test_rows": int(
                repeated[repeated.method == METHODS[0]]
                .unseen_combo_test_rows.gt(0)
                .sum()
            ),
            "summary": repeat_summary.set_index("method").to_dict(orient="index"),
        },
        "hardware_held_out": {
            "folds": int(len(collision)),
            "held_out_combo_per_fold": True,
            "scores": {
                row["method"]: {"mse": row["mse"], "r_squared": row["r_squared"]}
                for row in held_out_scores
            },
        },
        "largest_same_feature_outcome_range": collision.sort_values(
            "range", ascending=False
        )
        .iloc[0]
        .to_dict(),
    }
    (SUMMARIES / "extended_model_evaluation.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    make_figures(repeated, collision)
    return receipt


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


def main() -> int:
    receipt = evaluate(pd.read_csv(DATA))
    print(
        json.dumps(
            {
                "fixed_scores": receipt["fixed_split"]["scores"],
                "repeated_summary": receipt["repeated_splits"]["summary"],
                "hardware_held_out": receipt["hardware_held_out"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
