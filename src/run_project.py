"""Rebuild the CS 210 MLPerf analysis from the checked-in source snapshot."""

from __future__ import annotations

import json

if __package__:
    from .data_prep import clean_records
    from .sqlite_store import load_sqlite
    from .analysis import analyze
    from .paths import OUTPUTS
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_prep import clean_records
    from src.sqlite_store import load_sqlite
    from src.analysis import analyze
    from src.paths import OUTPUTS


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
