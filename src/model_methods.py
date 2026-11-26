"""Define matched estimators and scoring for every evaluation split."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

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
