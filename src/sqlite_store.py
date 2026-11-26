"""Build the normalized SQLite database from cleaned records."""

from __future__ import annotations

import sqlite3

import pandas as pd

from .paths import ROOT, OUTPUTS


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
