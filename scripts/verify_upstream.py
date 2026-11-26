"""Verify every filtered coursework row against the pinned official MLPerf v5.1 JSON."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "data/raw/official/summary_results.json"
SNAPSHOT = ROOT / "data/raw/mlperf_v5_1_llama2_70b_99_server.csv"
RECEIPT = ROOT / "data/raw/official/source_verification.json"
GITHUB_BLOB_SHA = "dec222fe778b3b607a2f827d323e258964159742"
UPSTREAM_URL = (
    "https://github.com/mlcommons/inference_results_v5.1/blob/main/summary_results.json"
)


def verify_records(source_bytes: bytes, snapshot: pd.DataFrame) -> dict:
    source = json.loads(source_bytes)
    if not isinstance(source, list):
        raise ValueError("Expected the official summary to contain a JSON list")
    selected = [
        record
        for record in source
        if str(record.get("UsedModel") or record.get("Model") or "").lower()
        == "llama2-70b-99"
        and str(record.get("Scenario") or "").lower() == "server"
        and record.get("Performance_Units") == "Tokens/s"
        and record.get("Suite") == "datacenter"
        and record.get("Category") == "closed"
        and record.get("Availability") == "available"
        and str(record.get("Accelerator") or "").lower().startswith(("amd", "nvidia"))
    ]
    source_by_id = {str(row["ID"]): row for row in selected}
    local_by_id = snapshot.set_index("submission_id", verify_integrity=True)
    missing = sorted(set(local_by_id.index) - set(source_by_id))
    additional = sorted(set(source_by_id) - set(local_by_id.index))
    mismatches: dict[str, list[str]] = {
        field: []
        for field in (
            "system_name",
            "submitter",
            "accelerator_description",
            "vendor",
            "server_throughput",
        )
    }
    whitespace_normalizations = []
    for submission_id in sorted(set(local_by_id.index) & set(source_by_id)):
        local = local_by_id.loc[submission_id]
        upstream = source_by_id[submission_id]
        source_system = str(upstream["System"])
        if (
            str(local.system_name) != source_system
            and str(local.system_name) == source_system.strip()
        ):
            whitespace_normalizations.append(submission_id)
        if str(local.system_name) != source_system.strip():
            mismatches["system_name"].append(submission_id)
        if str(local.submitter) != str(upstream["Submitter"]):
            mismatches["submitter"].append(submission_id)
        description = str(upstream["Accelerator"]).strip()
        if upstream.get("a#") not in (None, ""):
            description += f" x {upstream['a#']}"
        if str(local.accelerator_description) != description:
            mismatches["accelerator_description"].append(submission_id)
        vendor = "AMD" if description.lower().startswith("amd") else "NVIDIA"
        if str(local.vendor) != vendor:
            mismatches["vendor"].append(submission_id)
        if (
            abs(float(local.server_throughput) - float(upstream["Performance_Result"]))
            > 1e-6
        ):
            mismatches["server_throughput"].append(submission_id)

    blob = b"blob " + str(len(source_bytes)).encode() + b"\0" + source_bytes
    blob_sha = hashlib.sha1(blob).hexdigest()
    result = {
        "passed": not missing
        and not additional
        and not any(mismatches.values())
        and blob_sha == GITHUB_BLOB_SHA,
        "upstream_url": UPSTREAM_URL,
        "upstream_blob_sha1": blob_sha,
        "upstream_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_records": len(source),
        "selected_records": len(selected),
        "snapshot_records": len(snapshot),
        "filter": {
            "model": "llama2-70b-99",
            "scenario": "Server",
            "unit": "Tokens/s",
            "suite": "datacenter",
            "category": "closed",
            "availability": "available",
            "accelerator_vendors": ["AMD", "NVIDIA"],
        },
        "missing_snapshot_ids": missing,
        "additional_upstream_ids": additional,
        "field_mismatches": mismatches,
        "system_name_trailing_whitespace_normalized_ids": whitespace_normalizations,
        "not_in_upstream_json": ["official_table_line"],
    }
    return result


def main() -> int:
    result = verify_records(UPSTREAM.read_bytes(), pd.read_csv(SNAPSHOT))
    RECEIPT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
