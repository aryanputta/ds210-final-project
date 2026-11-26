"""Rebuild the CS 210 MLPerf analysis from the checked-in source snapshot."""

from __future__ import annotations

import json

if __package__:
    from .analysis import analyze
    from .data_prep import clean_records
    from .paths import OUTPUTS
    from .sqlite_store import load_sqlite
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.analysis import analyze
    from src.data_prep import clean_records
    from src.paths import OUTPUTS
    from src.sqlite_store import load_sqlite


def main() -> None:
    data, counts = clean_records()
    load_sqlite(data)
    analyze(data, counts)
    print(
        json.dumps(
            {
                "cleaning": counts,
                "metrics": json.loads(
                    (OUTPUTS / "summaries/regression_metrics.json").read_text()
                ),
                "checks": json.loads(
                    (OUTPUTS / "summaries/validation_checks.json").read_text()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
