"""Project input and output locations shared by the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mlperf_v5_1_llama2_70b_99_server.csv"
PROCESSED = ROOT / "data/processed"
OUTPUTS = ROOT / "outputs"
SUMMARIES = OUTPUTS / "summaries"
FIGURES = OUTPUTS / "figures"
