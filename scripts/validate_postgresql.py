"""Load the project schema and selected records into the optional PGlite runtime."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/cleaned_submissions.csv"
NODE_SCRIPT = ROOT / "postgres_validation/validate.mjs"


def main() -> int:
    data = pd.read_csv(DATA)
    systems = data.drop_duplicates("system_name", keep="first")

    def optional_int(value: object) -> int | None:
        return None if pd.isna(value) else int(value)

    payload = {
        "systems": [
            {
                "system_id": row.system_name,
                "system_name": row.system_name,
                "vendor": row.vendor,
                "accelerator_description": row.accelerator_description,
                "accelerator_count": optional_int(row.accelerator_count),
                "memory_gb_per_accelerator": optional_int(
                    row.memory_gb_per_accelerator
                ),
            }
            for row in systems.itertuples(index=False)
        ],
        "submissions": [
            {
                "submission_id": row.submission_id,
                "system_id": row.system_name,
                "submitter": row.submitter,
                "throughput": float(row.server_throughput),
                "source_line": int(row.official_table_line),
            }
            for row in data.itertuples(index=False)
        ],
    }
    result = subprocess.run(
        ["node", str(NODE_SCRIPT)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=ROOT / "postgres_validation",
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
