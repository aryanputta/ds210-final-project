import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import mean_squared_error, r2_score

from scripts.download_dataset import filter_records

ROOT = Path(__file__).resolve().parents[1]


def test_cleaning_counts_and_vendor_rows():
    counts = json.loads((ROOT / "outputs/summaries/cleaning_counts.json").read_text())
    assert counts["source_rows"] == 43
    assert counts["unique_submission_rows"] == 43
    assert counts["duplicate_rows_removed"] == 0
    assert counts["vendor_rows"] == {"AMD": 16, "NVIDIA": 27}
    assert counts["model_rows"] == 37
    assert counts["model_vendor_rows"] == {"AMD": 14, "NVIDIA": 23}
    assert counts["mixed_configuration_rows"] == 2
    assert counts["missing_accelerator_count_rows"] == 0
    assert counts["missing_memory_rows"] == 4
    assert counts["unparseable_hardware_rows"] == 4


def test_official_source_filter_keeps_only_target_server_records():
    source_records = [
        {
            "ID": "5.1-test-amd",
            "Submitter": "Example",
            "System": "AMD system",
            "Accelerator": "AMD MI300X 192GB HBM3",
            "a#": 8,
            "UsedModel": "llama2-70b-99",
            "Model": "llama2-70b-99",
            "Scenario": "Server",
            "Performance_Units": "Tokens/s",
            "Performance_Result": 123.5,
        },
        {
            "ID": "5.1-test-wrong-model",
            "Submitter": "Example",
            "System": "AMD system",
            "Accelerator": "AMD MI300X 192GB HBM3",
            "a#": 8,
            "Model": "llama3-70b",
            "Scenario": "Server",
            "Performance_Units": "Tokens/s",
            "Performance_Result": 123.5,
        },
        {
            "ID": "5.1-test-wrong-scenario",
            "Submitter": "Example",
            "System": "NVIDIA system",
            "Accelerator": "NVIDIA H100 80GB",
            "a#": 8,
            "Model": "llama2-70b-99",
            "Scenario": "Offline",
            "Performance_Units": "Tokens/s",
            "Performance_Result": 123.5,
        },
    ]

    selected = filter_records(source_records)
    assert selected["submission_id"].tolist() == ["5.1-test-amd"]
    assert selected.loc[0, "vendor"] == "AMD"
    assert selected.loc[0, "server_throughput"] == 123.5
    assert selected.loc[0, "accelerator_description"].endswith("x 8")


def test_database_keys_and_full_join():
    with sqlite3.connect(ROOT / "outputs/cs210_mlperf.sqlite") as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        joined = connection.execute(
            "SELECT COUNT(*) FROM submission b JOIN workload w USING(workload_id) JOIN system s USING(system_id)"
        ).fetchone()[0]
        assert joined == 43


def test_sql_and_pandas_vendor_counts_match():
    check = json.loads((ROOT / "outputs/summaries/validation_checks.json").read_text())
    assert check["sql_pandas_vendor_counts_match"] is True
    assert check["sql_pandas_vendor_summary_match"] is True
    assert check["all_records_joined"] is True
    sql = pd.read_csv(ROOT / "outputs/summaries/sql_vendor_summary.csv").set_index(
        "vendor"
    )["count"]
    pandas = pd.read_csv(
        ROOT / "outputs/summaries/vendor_throughput_summary.csv"
    ).set_index("vendor")["count"]
    pd.testing.assert_series_equal(
        sql.sort_index(), pandas.sort_index(), check_names=False
    )


def test_regression_split_and_plot_outputs():
    metrics = json.loads(
        (ROOT / "outputs/summaries/regression_metrics.json").read_text()
    )
    assert metrics["train_rows"] == 29
    assert metrics["test_rows"] == 8
    assert metrics["split"].endswith("random_state=42")
    for name in [
        "submission_coverage.png",
        "throughput_distribution_by_vendor.png",
        "throughput_by_memory.png",
        "database_schema.png",
    ]:
        assert (ROOT / "outputs/figures" / name).stat().st_size > 10_000


def test_three_method_comparison_uses_one_fixed_split():
    comparison = json.loads(
        (ROOT / "outputs/summaries/model_comparison_metrics.json").read_text()
    )
    assert comparison["train_rows"] == 29
    assert comparison["test_rows"] == 8
    assert len(comparison["train_submission_ids"]) == 29
    assert len(comparison["test_submission_ids"]) == 8
    assert not set(comparison["train_submission_ids"]) & set(
        comparison["test_submission_ids"]
    )
    assert set(comparison["models"]) == {
        "linear_regression",
        "decision_tree",
        "training_mean_baseline",
    }
    assert comparison["decision_tree_settings"] == {
        "max_depth": 3,
        "min_samples_leaf": 2,
        "random_state": 42,
    }
    predictions = pd.read_csv(
        ROOT / "outputs/summaries/model_comparison_test_predictions.csv"
    )
    assert len(predictions) == comparison["test_rows"]
    assert set(predictions["submission_id"].astype(str)) == set(
        comparison["test_submission_ids"]
    )
    for name in ["linear_regression", "decision_tree", "training_mean_baseline"]:
        assert f"predicted_{name}" in predictions
        expected = comparison["models"][name]
        assert expected["mse"] == pytest.approx(
            mean_squared_error(
                predictions["server_throughput"], predictions[f"predicted_{name}"]
            )
        )
        assert expected["r_squared"] == pytest.approx(
            r2_score(predictions["server_throughput"], predictions[f"predicted_{name}"])
        )
