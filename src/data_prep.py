"""Clean the official MLPerf slice and record every exclusion."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .paths import OUTPUTS, PROCESSED, RAW


def clean_records() -> tuple[pd.DataFrame, dict]:
    """Load the fixed MLPerf slice, retain usable rows, and record cleaning counts."""
    raw = pd.read_csv(RAW)
    before = len(raw)
    raw = raw.drop_duplicates(subset="submission_id", keep="first").copy()
    after_duplicates = len(raw)
    raw["accelerator_count"] = raw.accelerator_description.str.extract(
        r"x\s*(\d+)\s*$"
    )[0]
    raw["memory_gb_per_accelerator"] = raw.accelerator_description.str.extract(
        r"(\d+)\s*GB", flags=re.I
    )[0]
    raw["accelerator_count"] = pd.to_numeric(raw.accelerator_count, errors="coerce")
    raw["memory_gb_per_accelerator"] = pd.to_numeric(
        raw.memory_gb_per_accelerator, errors="coerce"
    )
    raw["server_throughput"] = pd.to_numeric(raw.server_throughput, errors="coerce")
    # Mixed accelerator submissions stay in summaries but cannot map to one feature pair.
    raw["is_homogeneous"] = ~raw.accelerator_description.str.contains(
        r"\),\s*(?:AMD|NVIDIA)", case=False, regex=True, na=False
    )
    valid = raw.dropna(subset=["vendor", "server_throughput"]).copy()
    valid = valid[np.isfinite(valid.server_throughput)].copy()
    model = valid[
        valid.is_homogeneous
        & valid.accelerator_count.notna()
        & valid.memory_gb_per_accelerator.notna()
    ].copy()
    model["accelerator_count"] = model.accelerator_count.astype(int)
    model["memory_gb_per_accelerator"] = model.memory_gb_per_accelerator.astype(int)
    counts = {
        "source_rows": before,
        "unique_submission_rows": after_duplicates,
        "duplicate_rows_removed": before - after_duplicates,
        "descriptive_rows": len(valid),
        "model_rows": len(model),
        "mixed_or_unparsed_excluded_from_models": len(valid) - len(model),
        "mixed_configuration_rows": int((~valid.is_homogeneous).sum()),
        "missing_accelerator_count_rows": int(valid.accelerator_count.isna().sum()),
        "missing_memory_rows": int(valid.memory_gb_per_accelerator.isna().sum()),
        "unparseable_hardware_rows": int(
            (
                valid.accelerator_count.isna() | valid.memory_gb_per_accelerator.isna()
            ).sum()
        ),
        "vendor_rows": valid.vendor.value_counts().sort_index().to_dict(),
        "model_vendor_rows": model.vendor.value_counts().sort_index().to_dict(),
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    valid.to_csv(PROCESSED / "cleaned_submissions.csv", index=False)
    model.to_csv(PROCESSED / "model_records.csv", index=False)
    (OUTPUTS / "summaries").mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "summaries/cleaning_counts.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    return valid, counts
