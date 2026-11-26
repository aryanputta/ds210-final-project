"""Check the pinned official source and the verifier's response to a changed result."""

import pandas as pd

from scripts.verify_upstream import SNAPSHOT, UPSTREAM, verify_records


def test_official_source_matches_snapshot_and_unit():
    receipt = verify_records(UPSTREAM.read_bytes(), pd.read_csv(SNAPSHOT))
    assert receipt["passed"]
    assert receipt["selected_records"] == receipt["snapshot_records"] == 43
    assert receipt["filter"]["unit"] == "Tokens/s"
    assert not any(receipt["field_mismatches"].values())
    assert len(receipt["system_name_trailing_whitespace_normalized_ids"]) == 2


def test_changed_real_throughput_is_detected():
    changed = pd.read_csv(SNAPSHOT)
    changed.loc[0, "server_throughput"] += 1
    receipt = verify_records(UPSTREAM.read_bytes(), changed)
    assert not receipt["passed"]
    assert receipt["field_mismatches"]["server_throughput"] == [
        changed.loc[0, "submission_id"]
    ]
