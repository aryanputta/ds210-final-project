"""Download the official MLPerf summary and export the selected inference rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = (
    "https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/"
    "main/summary_results.json"
)
RAW_OUTPUT = ROOT / "data/raw/official/mlperf_v5_1_summary_results.json"
CSV_OUTPUT = ROOT / "data/raw/official/mlperf_v5_1_llama2_70b_99_server.csv"
MANIFEST_OUTPUT = ROOT / "data/raw/official/download_manifest.json"
SNAPSHOT = ROOT / "data/raw/mlperf_v5_1_llama2_70b_99_server.csv"


def filter_records(records: list[dict]) -> pd.DataFrame:
    """Select 99-target Llama 2 70B Server rows measured in tokens per second."""
    rows = []
    for record_index, record in enumerate(records, start=1):
        model = str(record.get("UsedModel") or record.get("Model") or "").lower()
        accelerator = str(record.get("Accelerator") or "").strip()
        scenario = str(record.get("Scenario") or "").strip().lower()
        units = str(record.get("Performance_Units") or "").strip().lower()
        if model != "llama2-70b-99" or scenario != "server" or units != "tokens/s":
            continue

        # The selected slice compares the two accelerator vendors in the proposal.
        accelerator_lower = accelerator.lower()
        if accelerator_lower.startswith("amd"):
            vendor = "AMD"
        elif accelerator_lower.startswith("nvidia"):
            vendor = "NVIDIA"
        else:
            continue

        count = record.get("a#")
        description = accelerator
        if count not in (None, ""):
            description = f"{accelerator} x {count}"
        rows.append(
            {
                "submission_id": str(record["ID"]),
                "system_name": str(record["System"]),
                "submitter": str(record["Submitter"]),
                "accelerator_description": description,
                "vendor": vendor,
                "server_throughput": float(record["Performance_Result"]),
                "source_record_index": record_index,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("The source contained no matching Server workload rows.")
    if result["submission_id"].duplicated().any():
        duplicates = result.loc[
            result["submission_id"].duplicated(keep=False), "submission_id"
        ].tolist()
        raise ValueError(f"The selected source rows have duplicate IDs: {duplicates}")
    return result.sort_values("submission_id").reset_index(drop=True)


def download_source(url: str = SOURCE_URL) -> tuple[list[dict], str]:
    """Fetch and parse the public upstream JSON, returning its SHA-256 digest."""
    request = Request(url, headers={"User-Agent": "CS210-MLPerf-course-project/1.0"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("Expected the MLCommons summary source to be a JSON list.")
    return records, digest


def compare_snapshot(downloaded: pd.DataFrame) -> dict:
    """Compare stable IDs and throughput with the checked-in 43-row snapshot."""
    existing = pd.read_csv(SNAPSHOT)
    actual = downloaded.set_index("submission_id")["server_throughput"].sort_index()
    expected = existing.set_index("submission_id")["server_throughput"].sort_index()
    missing = sorted(set(expected.index) - set(actual.index))
    added = sorted(set(actual.index) - set(expected.index))
    common = sorted(set(actual.index) & set(expected.index))
    mismatched_values = [
        submission_id
        for submission_id in common
        if abs(float(actual[submission_id]) - float(expected[submission_id])) > 1e-6
    ]
    return {
        "snapshot_rows": int(len(existing)),
        "downloaded_rows": int(len(downloaded)),
        "missing_submission_ids": missing,
        "additional_submission_ids": added,
        "throughput_mismatches": mismatched_values,
        "matches_checked_in_snapshot": not (missing or added or mismatched_values),
    }


def main() -> int:
    """Save the full upstream source, the selected CSV, and a provenance manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default=SOURCE_URL, help="Official raw MLPerf summary JSON URL."
    )
    args = parser.parse_args()

    try:
        records, digest = download_source(args.url)
    except Exception as exc:  # keep the checked-in snapshot usable when offline
        parser.error(f"Could not download the official source: {exc}")

    selected = filter_records(records)
    comparison = compare_snapshot(selected)
    RAW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    RAW_OUTPUT.write_text(json.dumps(records, indent=2) + "\n")
    selected.to_csv(CSV_OUTPUT, index=False)
    manifest = {
        "source_url": args.url,
        "sha256": digest,
        "source_records": len(records),
        "selected_records": len(selected),
        "filter": {
            "model": "llama2-70b-99",
            "scenario": "Server",
            "performance_units": "Tokens/s",
            "accelerator_vendors": ["AMD", "NVIDIA"],
        },
        "snapshot_comparison": comparison,
    }
    MANIFEST_OUTPUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
