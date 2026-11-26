"""Run the paired MLPerf model evaluation and print its receipt."""

from __future__ import annotations

import json

import pandas as pd

if __package__:
    from .model_evaluation import evaluate
    from .model_methods import METHODS, SEEDS
    from .paths import ROOT
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.model_evaluation import evaluate
    from src.model_methods import METHODS, SEEDS
    from src.paths import ROOT

DATA = ROOT / "data/processed/model_records.csv"


def main() -> int:
    receipt = evaluate(pd.read_csv(DATA))
    print(
        json.dumps(
            {
                "fixed_scores": receipt["fixed_split"]["scores"],
                "repeated_summary": receipt["repeated_splits"]["summary"],
                "hardware_held_out": receipt["hardware_held_out"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
