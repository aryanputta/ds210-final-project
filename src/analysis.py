"""Calculate descriptive summaries, clusters, models, and SQL checks."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .paths import PROCESSED, OUTPUTS
from .figures import make_figures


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
    make_figures(data, model_data)
