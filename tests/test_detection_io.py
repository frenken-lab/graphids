"""Frozen evidence requires hash-bound components and complete physical rows."""

import json

import numpy as np
import pytest

from graphids.artifacts import link, verify_link
from graphids.detection.io import read_evidence, save_evidence
from graphids.detection.policy import Evidence
from tests.event_fixtures import event_record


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
