"""Independent batch/stream, lifecycle, calibration and frozen-bundle checks."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphids._fs import atomic_write_json
from graphids.artifacts import link
from graphids.detection.assessment import assessment, verify_system
from graphids.detection.io import load_normal_profiles, read_evidence
from graphids.detection.parallel import ParallelGapStream, load_parallel, score_parallel
from graphids.detection.policy import (
    Evidence,
    Policy,
    apply_policy,
    parallel_gap_evidence,
)
from graphids.detection.profiles import control_scores
from tests.event_fixtures import detection_bundle, event_record


def test_stream_matches_independent_batch_oracle_and_resets(tmp_path):
    _, _, system_path, _ = detection_bundle(tmp_path, parallel=True)
    system = json.loads(system_path.read_text())
    legacy, _ = load_normal_profiles(system["profiles"])
    spec, extended = load_parallel(system, legacy)
    original = deepcopy((legacy, extended, spec.model_dump()))
    _, events = event_record(tmp_path, key="parity", local_context=True)
    old, new = control_scores(events, legacy), control_scores(events, extended)
    missing = Evidence(
        new["gap"],
        new["gap_supported"] & np.isin(events.arrays["ids"], spec.added_ids["v"]),
    )
    expected = parallel_gap_evidence(
        Evidence(old["gap"], old["gap_supported"]),
        missing,
        spec.legacy_threshold,
        spec.missing_threshold,
    )
    for size in (1, 2, events.count):
        directory = tmp_path / f"chunks-{size}"
        directory.mkdir()
        actual = score_parallel(
            events, legacy, extended, spec, directory, chunk_events=size
        )
        np.testing.assert_equal(actual["gap"].score, old["gap"])
        np.testing.assert_equal(actual["gap_missing"].score, missing.score)
        np.testing.assert_equal(actual["gap_missing"].supported, missing.supported)
        np.testing.assert_equal(actual["gap_parallel"].score, expected.score)
        assert not actual["gap_parallel"].supported[0]
    # Future observations and labels cannot alter a prefix; a new object resets history.
    identity = dict(
        recording=events.recording.key, source_digest=events.digest, vehicle="v"
    )
    stream = ParallelGapStream(legacy, extended, spec)
    prefix = stream.score(
        events.arrays["ids"][:3], events.arrays["times"][:3], row_start=0, **identity
    )
    np.testing.assert_equal(prefix["gap_parallel"].score, expected.score[:3])
    events.arrays["labels"] = np.full(events.count, -1)
    reset = ParallelGapStream(legacy, extended, spec).score(
        events.arrays["ids"], events.arrays["times"], row_start=0, **identity
    )
    np.testing.assert_equal(reset["gap_parallel"].score, expected.score)
    assert (legacy, extended, spec.model_dump()) == original
    unknown = ParallelGapStream(legacy, extended, spec).score(
        np.array([201, 201]),
        np.array([0.0, 1.0]),
        recording="unseen",
        source_digest="other",
        vehicle="unprofiled",
        row_start=0,
    )
    assert all(not component.supported.any() for component in unknown.values())


def test_stream_rejects_wrong_continuations_without_consuming_rows(tmp_path):
    _, _, path, _ = detection_bundle(tmp_path, parallel=True)
    system = json.loads(path.read_text())
    legacy, _ = load_normal_profiles(system["profiles"])
    spec, extended = load_parallel(system, legacy)
    stream = ParallelGapStream(legacy, extended, spec)
    identity = dict(recording="r", source_digest="digest", vehicle="v", row_start=0)
    stream.score(np.array([201]), np.array([100.0]), **identity)
    for changes in (
        dict(row_start=0),
        dict(recording="other"),
        dict(source_digest="other"),
        dict(vehicle="other"),
    ):
        with pytest.raises(ValueError, match="continuity"):
            stream.score(
                np.array([201]),
                np.array([101.0]),
                **(identity | dict(row_start=1) | changes),
            )
    with pytest.raises(ValueError, match="ordered"):
        stream.score(
            np.array([201]), np.array([99.0]), **(identity | dict(row_start=1))
        )
    assert stream.next_row == 1
    stream.score(np.array([201]), np.array([101.0]), **(identity | dict(row_start=1)))
    assert stream.next_row == 2


def test_bundle_rejects_mask_changes_old_stat_changes_and_unknown_schema(tmp_path):
    _, _, path, _ = detection_bundle(tmp_path, parallel=True)
    system = json.loads(path.read_text())
    assert verify_system(system).specialist == "gap_parallel"
    broken = deepcopy(system)
    broken["schema_version"] = 1
    broken["stage"] = "source_diagnostic"
    with pytest.raises(ValueError, match="schema version 2"):
        verify_system(broken)
    broken = deepcopy(system)
    broken["parallel_gap"]["added_ids"]["v"] = [201]
    with pytest.raises(ValueError, match="added-ID mask"):
        verify_system(broken)
    extension = Path(system["parallel_gap"]["extended_profiles"]["path"])
    profiles = json.loads(extension.read_text())
    profiles["v"]["timing_statistics"][0][0] += 1
    atomic_write_json(extension, profiles, allow_nan=False)
    with pytest.raises(ValueError, match="artifact hash"):
        verify_system(system)
    system["parallel_gap"]["extended_profiles"] = link(extension)
    with pytest.raises(ValueError, match="changed legacy"):
        verify_system(system)


@pytest.mark.parametrize(
    "backend",
    ["reference", pytest.param("official", marks=[pytest.mark.gpu, pytest.mark.slurm])],
)
def test_parallel_calibration_evaluation_and_saved_decision_parity(tmp_path, backend):
    device = "cuda" if backend == "official" else "cpu"
    _, _, system_path, roster_path = detection_bundle(
        tmp_path, backend=backend, parallel=True
    )
    original = json.loads(system_path.read_text())
    calibrated_dir = tmp_path / "calibrated"
    calibrated = assessment(
        system_path,
        link(system_path)["sha256"],
        roster_path,
        calibrated_dir,
        phase="calibration",
        cache_root=tmp_path / "cache",
        device=device,
        chunk_events=1,
    )
    assert calibrated["status"] == "complete"
    updated_path = calibrated_dir / "system.json"
    updated = json.loads(updated_path.read_text())
    assert updated["profiles"] == original["profiles"]
    assert updated["classifier"] == original["classifier"]
    assert (
        updated["parallel_gap"]["extended_profiles"]
        == original["parallel_gap"]["extended_profiles"]
    )
    assert updated["parallel_gap"]["added_ids"] == original["parallel_gap"]["added_ids"]
    assert (
        updated["parallel_gap"]["missing_threshold"]
        != original["parallel_gap"]["missing_threshold"]
    )
    # Calibration republishes evidence and decisions using the new branch thresholds.
    from graphids.data.events import EventRecording, materialize_events
    from graphids.data.recordings import AssessmentRoster

    roster = AssessmentRoster.model_validate_json(roster_path.read_text())
    calibration = roster.records[0].recording
    events = EventRecording(materialize_events(calibration, tmp_path / "cache"))
    saved = read_evidence(
        calibrated["evidence"],
        {calibration.key: events},
        required_components=("classifier", "gap_parallel"),
    )
    counts, _ = apply_policy(saved[calibration.key], Policy(**updated["policy"]))
    assert int(counts.sum()) == calibrated["aggregate"]["fp"] == 0
    reports = []
    for size in (1, 3):
        reports.append(
            assessment(
                updated_path,
                link(updated_path)["sha256"],
                roster_path,
                tmp_path / f"eval-{size}",
                phase="evaluation",
                cache_root=tmp_path / "cache",
                device=device,
                chunk_events=size,
            )
        )
    assert reports[0]["aggregate"] == reports[1]["aggregate"]
    assert reports[0]["aggregate"]["physical_rows"] == 4
    assert reports[0]["parallel_gap"] == updated["parallel_gap"]
    assert json.loads(system_path.read_text()) == original
    # Removing repeated missing-ID exposure must refuse calibration, not silently disable it.
    sparse = deepcopy(roster)
    rec = replace(
        calibration, key="sparse", session="sparse", path=str(tmp_path / "sparse.csv")
    )
    lines = Path(calibration.path).read_text().splitlines()
    Path(rec.path).write_text("\n".join(lines[:4]) + "\n")
    rec = replace(rec, sha256=link(rec.path)["sha256"])
    sparse.records[0].recording = rec
    sparse_path = tmp_path / "sparse-roster.json"
    atomic_write_json(sparse_path, sparse.model_dump(mode="json"), allow_nan=False)
    refused = assessment(
        system_path,
        link(system_path)["sha256"],
        sparse_path,
        tmp_path / "sparse-result",
        phase="calibration",
        cache_root=tmp_path / "cache",
        device=device,
        chunk_events=2,
    )
    assert refused["status"] == "not_ready"
    assert any("gap_missing" in reason for reason in refused["requirements"])
