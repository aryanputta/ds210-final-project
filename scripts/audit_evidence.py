"""Independently reconcile the checked-in CSV, SQLite data, SQL scripts, and saved predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_upstream import UPSTREAM, verify_records  # noqa: E402

SOURCE = ROOT / "data/raw/mlperf_v5_1_llama2_70b_99_server.csv"
DB = ROOT / "outputs/cs210_mlperf.sqlite"
RESULT = ROOT / "outputs/summaries/evidence_audit.json"


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def statements(path: Path) -> list[str]:
    return [part.strip() for part in path.read_text().split(";") if part.strip()]


def main() -> int:
    source = csv_rows(SOURCE)
    source_by_id = {row["submission_id"]: row for row in source}
    checks: dict[str, bool] = {
        "source_ids_unique": len(source_by_id) == len(source),
        "source_line_values_unique": len({r["official_table_line"] for r in source})
        == len(source),
    }
    upstream_receipt = verify_records(UPSTREAM.read_bytes(), pd.read_csv(SOURCE))
    checks["official_source_blob_and_all_43_rows_match"] = upstream_receipt["passed"]
    checks["official_source_unit_tokens_per_second"] = (
        upstream_receipt["selected_records"] == len(source)
        and upstream_receipt["filter"]["unit"] == "Tokens/s"
    )
    with sqlite3.connect(DB) as db:
        db.row_factory = sqlite3.Row
        joined = [
            dict(row)
            for row in db.execute(
                """
            SELECT b.submission_id, b.submitter, b.throughput, b.source_line,
                   s.system_name, s.vendor, s.accelerator_description
            FROM submission b JOIN system s ON b.system_id = s.system_id
            JOIN workload w ON b.workload_id = w.workload_id
            ORDER BY b.submission_id
        """
            )
        ]
        checks["database_ids_equal_source"] = {
            r["submission_id"] for r in joined
        } == set(source_by_id)
        checks["all_database_fields_equal_source"] = len(joined) == len(source) and all(
            row["submitter"] == source_by_id[row["submission_id"]]["submitter"]
            and row["system_name"] == source_by_id[row["submission_id"]]["system_name"]
            and row["vendor"] == source_by_id[row["submission_id"]]["vendor"]
            and row["accelerator_description"]
            == source_by_id[row["submission_id"]]["accelerator_description"]
            and row["source_line"]
            == int(source_by_id[row["submission_id"]]["official_table_line"])
            and abs(
                row["throughput"]
                - float(source_by_id[row["submission_id"]]["server_throughput"])
            )
            < 1e-9
            for row in joined
        )
        analysis_outputs = [
            [dict(row) for row in db.execute(sql)]
            for sql in statements(ROOT / "sql/analysis_queries.sql")
        ]
        validation_outputs = [
            [dict(row) for row in db.execute(sql)]
            for sql in statements(ROOT / "sql/validation_queries.sql")
        ]
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("workload", "system", "submission")
        }
        checks["foreign_keys_valid"] = validation_outputs[0] == []
        checks["full_join"] = validation_outputs[1][0][
            "joined_submission_count"
        ] == len(source)
        checks["workload_filter"] = len(
            validation_outputs[2]
        ) == 1 and validation_outputs[2][0]["submissions"] == len(source)
        unit_label = db.execute("SELECT throughput_unit FROM workload").fetchone()[0]
        checks["database_unit_matches_official_source"] = unit_label == "Tokens/s"

    by_vendor: dict[str, list[float]] = defaultdict(list)
    for row in source:
        by_vendor[row["vendor"]].append(float(row["server_throughput"]))
    independent_summary = {
        vendor: {
            "count": len(values),
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }
        for vendor, values in sorted(by_vendor.items())
    }
    checks["analysis_query_matches_independent_csv_summary"] = all(
        row["submission_count"] == independent_summary[row["vendor"]]["count"]
        and all(
            abs(row[sql_name] - independent_summary[row["vendor"]][metric]) < 1e-8
            for sql_name, metric in (
                ("average_throughput", "mean"),
                ("minimum_throughput", "min"),
                ("maximum_throughput", "max"),
            )
        )
        for row in analysis_outputs[0]
    )
    checks["trace_query_returns_every_source_id"] = {
        row["submission_id"] for row in analysis_outputs[1]
    } == set(source_by_id)
    model = csv_rows(ROOT / "data/processed/model_records.csv")
    model_ids = {row["submission_id"] for row in model}
    checks["model_rows_are_source_subset"] = len(model_ids) == len(
        model
    ) and model_ids <= set(source_by_id)
    comparison = json.loads(
        (ROOT / "outputs/summaries/model_comparison_metrics.json").read_text()
    )
    predictions = csv_rows(
        ROOT / "outputs/summaries/model_comparison_test_predictions.csv"
    )
    train_ids = set(comparison["train_submission_ids"])
    test_ids = set(comparison["test_submission_ids"])
    checks["split_partitions_model_rows"] = (
        not (train_ids & test_ids)
        and train_ids | test_ids == model_ids
        and {r["submission_id"] for r in predictions} == test_ids
    )
    actual = [float(row["server_throughput"]) for row in predictions]
    actual_mean = sum(actual) / len(actual)
    total_square = sum((value - actual_mean) ** 2 for value in actual)
    recalculated_metrics = {}
    for method, saved in comparison["models"].items():
        predicted = [float(row[f"predicted_{method}"]) for row in predictions]
        mse = sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)
        r_squared = (
            1 - sum((a - p) ** 2 for a, p in zip(actual, predicted)) / total_square
        )
        recalculated_metrics[method] = {"mse": mse, "r_squared": r_squared}
        checks[f"{method}_metrics_recalculated"] = (
            abs(mse - saved["mse"]) < 1e-5
            and abs(r_squared - saved["r_squared"]) < 1e-10
        )
    training_mean = sum(
        float(row["server_throughput"])
        for row in model
        if row["submission_id"] in train_ids
    ) / len(train_ids)
    checks["baseline_uses_training_mean"] = all(
        abs(float(row["predicted_training_mean_baseline"]) - training_mean) < 1e-9
        for row in predictions
    )
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    checks["source_hash_matches_brain_manifest"] = (
        source_hash
        == "79c6b1565f943e1e24992054ba4e6f3e9936daa84574c85691effec6b42d7c68"
    )
    extended = json.loads(
        (ROOT / "outputs/summaries/extended_model_evaluation.json").read_text()
    )
    repeated_scores = csv_rows(ROOT / "outputs/summaries/repeated_split_scores.csv")
    repeated_predictions = csv_rows(
        ROOT / "outputs/summaries/repeated_split_predictions.csv"
    )
    repeated_assignments = csv_rows(
        ROOT / "outputs/summaries/repeated_split_assignments.csv"
    )
    expected_methods = set(extended["methods"])
    all_repeats_valid = (
        len(repeated_scores) == 50 * 4 and len(repeated_predictions) == 50 * 8
    )
    for seed in range(50):
        score_rows = [row for row in repeated_scores if int(row["seed"]) == seed]
        prediction_rows = [
            row for row in repeated_predictions if int(row["seed"]) == seed
        ]
        assignments = [row for row in repeated_assignments if int(row["seed"]) == seed]
        train_rows = {
            row["submission_id"] for row in assignments if row["role"] == "train"
        }
        test_rows = {
            row["submission_id"] for row in assignments if row["role"] == "test"
        }
        all_repeats_valid &= (
            len(score_rows) == 4
            and {row["method"] for row in score_rows} == expected_methods
            and len(train_rows) == 29
            and len(test_rows) == 8
            and not (train_rows & test_rows)
            and train_rows | test_rows == model_ids
            and {row["submission_id"] for row in prediction_rows} == test_rows
        )
        if not prediction_rows:
            continue
        actual_repeat = [float(row["server_throughput"]) for row in prediction_rows]
        mean_repeat = sum(actual_repeat) / len(actual_repeat)
        total_repeat = sum((value - mean_repeat) ** 2 for value in actual_repeat)
        for score_row in score_rows:
            predicted_repeat = [
                float(row[f"predicted_{score_row['method']}"])
                for row in prediction_rows
            ]
            squared = sum((a - p) ** 2 for a, p in zip(actual_repeat, predicted_repeat))
            all_repeats_valid &= (
                abs(squared / len(actual_repeat) - float(score_row["mse"])) < 1e-5
                and abs(1 - squared / total_repeat - float(score_row["r_squared"]))
                < 1e-10
            )
    checks["fifty_shared_splits_and_all_200_scores_recalculated"] = bool(
        all_repeats_valid
    )
    held_out = csv_rows(ROOT / "outputs/summaries/hardware_held_out_predictions.csv")
    held_scores = csv_rows(ROOT / "outputs/summaries/hardware_held_out_scores.csv")
    held_valid = (
        len(held_out) == len(model)
        and {row["submission_id"] for row in held_out} == model_ids
    )
    if held_out:
        held_actual = [float(row["server_throughput"]) for row in held_out]
        held_mean = sum(held_actual) / len(held_actual)
        held_total = sum((value - held_mean) ** 2 for value in held_actual)
        for score_row in held_scores:
            held_predicted = [
                float(row[f"predicted_{score_row['method']}"]) for row in held_out
            ]
            squared = sum((a - p) ** 2 for a, p in zip(held_actual, held_predicted))
            held_valid &= (
                abs(squared / len(held_actual) - float(score_row["mse"])) < 1e-5
                and abs(1 - squared / held_total - float(score_row["r_squared"]))
                < 1e-10
            )
    checks["six_hardware_holdouts_and_scores_recalculated"] = bool(
        held_valid and len(held_scores) == 4
    )
    checks["fixed_third_model_uses_same_test_ids"] = (
        set(extended["fixed_split"]["test_ids"]) == test_ids
        and len(extended["fixed_split"]["scores"]) == 4
    )
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "source_csv_sha256": source_hash,
        "official_source_verification": upstream_receipt,
        "provenance_boundary": "The pinned official JSON verifies all 43 selected IDs and report fields after trimming two upstream system-name trailing spaces. The local official_table_line metadata is absent from that JSON.",
        "database_workload_unit_label": unit_label,
        "table_counts": counts,
        "source_vendor_summary": independent_summary,
        "executed_analysis_query_row_counts": [len(rows) for rows in analysis_outputs],
        "executed_validation_query_row_counts": [
            len(rows) for rows in validation_outputs
        ],
        "model_rows": len(model),
        "split_rows": {"train": len(train_ids), "test": len(test_ids)},
        "recalculated_metrics": recalculated_metrics,
        "extended_model_evaluation": {
            "repeat_count": 50,
            "repeated_prediction_rows": len(repeated_predictions),
            "held_out_hardware_combinations": len(
                {row["held_out_hardware_combo"] for row in held_out}
            ),
        },
    }
    RESULT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
