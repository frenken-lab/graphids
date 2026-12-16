"""Full physical-field verification, including optimized-Python execution."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import chain

import numpy as np
import pytest

from graphids.data.recordings import iter_rows
from graphids.data.verify import verify_recording
from tests.event_fixtures import event_record


@pytest.mark.parametrize(
    "field", ["times", "ids", "lengths", "labels", "payload", "padding"]
)
def test_every_physical_field_and_padding_is_checked(tmp_path, field):
    _, events = event_record(tmp_path)
    events.arrays = {name: np.array(values) for name, values in events.arrays.items()}
    name = "payload" if field == "padding" else field
    index = (0, 7 if field == "padding" else 0) if name == "payload" else 0
    events.arrays[name][index] += 1
    with pytest.raises(ValueError, match=f"physical row 1: {name} differs"):
        verify_recording(events)


@pytest.mark.parametrize(
    "defect", ["dtype", "extra_row", "short_row", "metadata", "units", "digest"]
)
def test_cache_structure_identity_and_declared_units_are_checked(tmp_path, defect):
    rec, events = event_record(tmp_path)
    events.arrays = {name: np.array(values) for name, values in events.arrays.items()}
    if defect == "dtype":
        events.arrays["times"] = events.arrays["times"].astype(np.float32)
        message = "times dtype"
    elif defect in ("extra_row", "short_row"):
        events.arrays["ids"] = (
            np.r_[events.arrays["ids"], 1]
            if defect == "extra_row"
            else events.arrays["ids"][:-1]
        )
        message = "ids shape"
    elif defect in ("metadata", "units"):
        events.recording = (
            replace(rec, vehicle="different")
            if defect == "metadata"
            else replace(rec, timestamp_unit="milliseconds")
        )
        message = "recording metadata"
    else:
        events.digest = "0" * 64
        message = "metadata digest"
    with pytest.raises(ValueError, match=message):
        verify_recording(events, expected_recording=rec)


def test_publisher_stream_preserves_ties_order_labels_and_exact_coverage(tmp_path):
    rec, events = event_record(tmp_path)
    rows = list(iter_rows(rec))
    receipt = verify_recording(events, original_rows=iter(rows))
    assert receipt["frames"] == 6 and receipt["equal_timestamp_successors"] == 1
    assert receipt["publisher_rows_checked"] and receipt["positive_frames"] == 1
    for bad in (rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match="publisher row"):
            verify_recording(events, original_rows=iter(bad))
    reordered = [rows[0], rows[2], rows[1], *rows[3:]]
    with pytest.raises(
        ValueError, match="physical row 2: labels differs from publisher"
    ):
        verify_recording(events, original_rows=iter(reordered))
    reversed_labels = [dict(row, label=1 - row["label"]) for row in rows]
    with pytest.raises(ValueError, match="labels differs from publisher"):
        verify_recording(events, original_rows=iter(reversed_labels))


def test_publisher_comparison_does_not_override_positive_normal_labels(tmp_path):
    rec, events = event_record(tmp_path, normal=True)
    rows = list(iter_rows(rec))
    rows[0]["label"] = 1
    with pytest.raises(ValueError, match="labels differs from publisher"):
        verify_recording(events, original_rows=iter(rows))


def test_canonical_row_coverage_and_content_hash_remain_required(tmp_path, monkeypatch):
    rec, events = event_record(tmp_path)
    rows = list(iter_rows(rec))
    import graphids.data.verify as verification

    monkeypatch.setattr(verification, "iter_rows", lambda rec: iter(rows[:-1]))
    with pytest.raises(ValueError, match="canonical row coverage is short"):
        verify_recording(events)
    monkeypatch.setattr(verification, "iter_rows", lambda rec: chain(rows, [rows[-1]]))
    with pytest.raises(ValueError, match="canonical rows exceed"):
        verify_recording(events)
    with open(rec.path, "a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="canonical file identity"):
        verify_recording(events)


def test_optimized_python_cannot_skip_verification(tmp_path):
    _, events = event_record(tmp_path)
    payload = np.load(events.path / "payload.npy", mmap_mode="r+")
    payload[0, 0] ^= 1
    payload.flush()
    code = """from pathlib import Path
import sys
from graphids.data.events import EventRecording
from graphids.data.verify import verify_recording
verify_recording(EventRecording(Path(sys.argv[1])))
"""
    completed = subprocess.run(
        [sys.executable, "-O", "-c", code, str(events.path)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "physical row 1: payload differs" in completed.stderr


def test_metadata_count_and_cached_content_cannot_hide_a_short_canonical_file(tmp_path):
    _, events = event_record(tmp_path)
    metadata = json.loads((events.path / "metadata.json").read_text())
    events.count = metadata["count"] + 1
    events.arrays = {
        name: np.concatenate((values, values[-1:]))
        for name, values in events.arrays.items()
    }
    with pytest.raises(ValueError, match="canonical row coverage is short"):
        verify_recording(events)
