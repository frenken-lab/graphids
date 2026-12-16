"""Exact joins across old packed artifacts and new independent evidence."""

import json

import numpy as np
import pytest

from graphids.artifacts import link, verify_link
from graphids.detection.io import read_evidence, read_saved_evidence, save_evidence
from graphids.detection.policy import Evidence
from graphids.evaluation import EventScores
from tests.event_fixtures import event_record


def test_reader_rejects_changed_sources_rows_and_missing_coverage(tmp_path):
    _, events = event_record(tmp_path)
    records = {events.recording.key: events}
    values = np.column_stack(
        [events.arrays[k] for k in ("times", "ids", "labels")]
        + [
            np.linspace(0, 1, events.count),
            np.full(events.count, np.nan),
            np.zeros(events.count),
        ]
    )
    directory = tmp_path / "saved"
    writer = EventScores(directory, heads=("classification",))
    writer.write(
        values[:2],
        recording=events.recording.key,
        source_digest=events.digest,
        row_start=0,
    )
    writer.write(
        values[2:],
        recording=events.recording.key,
        source_digest=events.digest,
        row_start=2,
    )
    writer.finish({events.recording.key: events.count})
    out = tmp_path / "reader"
    out.mkdir()
    scores = read_saved_evidence(directory, records, "classification", out)
    np.testing.assert_equal(scores[events.recording.key].score, values[:, 3])
    index = save_evidence(
        tmp_path / "evidence",
        records,
        {events.recording.key: dict(classifier=scores[events.recording.key])},
    )
    assert verify_link(index).is_file()
    original = json.loads((directory / "index.json").read_text())
    for field, value in (("row_start", 1), ("source_digest", "changed")):
        changed = json.loads(json.dumps(original))
        changed["chunks"][0][field] = value
        (directory / "index.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="prediction"):
            read_saved_evidence(directory, records, "classification", out)
    (directory / "index.json").write_text(json.dumps(original))
    packed = np.memmap(
        directory / "scores.bin", dtype="<f8", mode="r+", shape=values.shape
    )
    packed[0, 1] += 1
    packed.flush()
    with pytest.raises(ValueError, match="timestamps/IDs/labels"):
        read_saved_evidence(directory, records, "classification", out)


def test_frozen_evidence_requires_exact_coverage_and_intact_components(tmp_path):
    _, events = event_record(tmp_path)
    records = {events.recording.key: events}
    components = {
        name: Evidence(np.linspace(0, 1, events.count), np.ones(events.count, bool))
        for name in ("classifier", "novelty", "gap", "byte_transition")
    }
    entry = save_evidence(
        tmp_path / "evidence", records, {events.recording.key: components}
    )
    restored = read_evidence(entry, records)[events.recording.key]
    for name, original in components.items():
        np.testing.assert_equal(restored[name].score, original.score)
        np.testing.assert_equal(restored[name].supported, original.supported)
    index_path = verify_link(entry)
    original = json.loads(index_path.read_text())
    for field, value in (("source_digest", "changed"), ("row_start", 1), ("count", 1)):
        changed = json.loads(json.dumps(original))
        changed["records"][0][field] = value
        index_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="source/row coverage"):
            read_evidence(link(index_path), records)
    for rows, message in (
        ([], "incomplete"),
        (original["records"] * 2, "duplicate"),
    ):
        index_path.write_text(json.dumps(original | {"records": rows}))
        with pytest.raises(ValueError, match=message):
            read_evidence(link(index_path), records)
    index_path.write_text(json.dumps(original))
    artifact = original["records"][0]["components"]["gap"]
    values = np.load(artifact["path"], mmap_mode="r+")
    values[0, 1] = 0.5
    values.flush()
    with pytest.raises(ValueError, match="artifact hash differs"):
        read_evidence(link(index_path), records)
    original["records"][0]["components"]["gap"] = link(artifact["path"])
    index_path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="shape/dtype/support"):
        read_evidence(link(index_path), records)
