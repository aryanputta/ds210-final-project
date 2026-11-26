import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import mean_squared_error, r2_score

from src.evaluate_models import METHODS, SEEDS

ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = ROOT / "outputs/summaries"


def test_fixed_split_reuses_the_original_eight_rows_and_scores():
    old = json.loads((SUMMARIES / "model_comparison_metrics.json").read_text())
    new = json.loads((SUMMARIES / "extended_model_evaluation.json").read_text())
    assert new["fixed_split"]["test_ids"] == old["test_submission_ids"]
    assert new["fixed_split"]["train_ids"] == old["train_submission_ids"]
    for method in ("linear_regression", "decision_tree", "training_mean_baseline"):
        assert new["fixed_split"]["scores"][method]["mse"] == pytest.approx(
            old["models"][method]["mse"]
        )
        assert new["fixed_split"]["scores"][method]["r_squared"] == pytest.approx(
            old["models"][method]["r_squared"]
        )
    predictions = pd.read_csv(SUMMARIES / "four_method_fixed_test_predictions.csv")
    assert set(predictions.submission_id) == set(new["fixed_split"]["test_ids"])
    assert len(predictions) == 8


def test_fifty_repeats_use_one_identical_partition_per_method():
    scores = pd.read_csv(SUMMARIES / "repeated_split_scores.csv")
    assignments = pd.read_csv(SUMMARIES / "repeated_split_assignments.csv")
    predictions = pd.read_csv(SUMMARIES / "repeated_split_predictions.csv")
    model_ids = set(
        pd.read_csv(ROOT / "data/processed/model_records.csv").submission_id
    )
    assert set(scores.seed) == set(SEEDS)
    assert len(scores) == len(SEEDS) * len(METHODS)
    assert len(predictions) == len(SEEDS) * 8
    for seed in SEEDS:
        rows = scores[scores.seed == seed]
        assert set(rows.method) == set(METHODS)
        assert rows.train_rows.eq(29).all() and rows.test_rows.eq(8).all()
        split = assignments[assignments.seed == seed]
        assert len(split) == 37 and set(split.submission_id) == model_ids
        assert split.submission_id.is_unique
        assert split.role.value_counts().to_dict() == {"train": 29, "test": 8}
        predicted = predictions[predictions.seed == seed]
        assert set(predicted.submission_id) == set(
            split[split.role == "test"].submission_id
        )
        for row in rows.itertuples():
            assert row.mse == pytest.approx(
                mean_squared_error(
                    predicted.server_throughput, predicted[f"predicted_{row.method}"]
                )
            )
            assert row.r_squared == pytest.approx(
                r2_score(
                    predicted.server_throughput, predicted[f"predicted_{row.method}"]
                )
            )
    summary = pd.read_csv(SUMMARIES / "repeated_split_summary.csv").set_index("method")
    assert summary.lowest_mse_runs.sum() == len(SEEDS)
    for method in METHODS:
        assert summary.loc[method, "median_mse"] == pytest.approx(
            scores[scores.method == method].mse.median()
        )


def test_held_out_hardware_predictions_cover_every_real_record_once():
    model = pd.read_csv(ROOT / "data/processed/model_records.csv")
    predictions = pd.read_csv(SUMMARIES / "hardware_held_out_predictions.csv")
    scores = pd.read_csv(SUMMARIES / "hardware_held_out_scores.csv").set_index("method")
    assert len(predictions) == len(model) == 37
    assert predictions.submission_id.is_unique
    assert set(predictions.submission_id) == set(model.submission_id)
    assert predictions.held_out_hardware_combo.nunique() == 6
    for row in predictions.itertuples():
        assert (
            row.held_out_hardware_combo
            == f"{row.accelerator_count}x{row.memory_gb_per_accelerator}GB"
        )
    for method in METHODS:
        actual = predictions.server_throughput
        predicted = predictions[f"predicted_{method}"]
        assert scores.loc[method, "mse"] == pytest.approx(
            mean_squared_error(actual, predicted)
        )
        assert scores.loc[method, "r_squared"] == pytest.approx(
            r2_score(actual, predicted)
        )


def test_explanation_figures_exist():
    for name in ("repeated_model_comparison.png", "same_feature_throughput_range.png"):
        assert (ROOT / "outputs/figures" / name).stat().st_size > 10_000
