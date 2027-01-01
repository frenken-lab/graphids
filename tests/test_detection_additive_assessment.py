"""One allocated base budget, zero-FP extension, and schema-3 assessment."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphids._fs import atomic_write_json
from graphids.artifacts import link
from graphids.data.recordings import AssessmentRoster
from graphids.detection.assessment import assessment, verify_system
from graphids.detection.io import read_evidence
from graphids.detection.parallel import ParallelGapSpec, calibrate_additive
from graphids.detection.policy import Evidence, Policy, apply_policy
from tests.event_fixtures import detection_bundle


def test_calibration_obeys_independent_integer_budget_oracle_and_zero_missing_allowance():
    n = 100000
    normal = np.ones(n, bool)
    supported = np.ones(n, bool)
    novel = np.zeros(n)
    novel[n // 2] = 1  # Reserve one of ten FP, then allocate floor(9 * .25) = 2 gaps.
    missing = np.zeros(n)
    missing[1] = 999
    missing[0] = 1e20  # Unsupported scores cannot determine a threshold or trigger.
    missing_support = supported.copy()
    missing_support[0] = False
    scores = dict(
        classifier=Evidence(np.linspace(0, 1, n), supported),
        novelty=Evidence(novel, supported),
        gap=Evidence(np.linspace(1, 0, n), supported),
        gap_missing=Evidence(missing, missing_support),
    )
    spec = ParallelGapSpec(
        extended_profiles=dict(path="unused", sha256="0" * 64),
        added_ids={},
        legacy_threshold=1,
        missing_threshold=1,
    )
    before = spec.model_dump()
    fitted, updated, branches, failures = calibrate_additive(
        scores, normal, Policy(fraction=0.25, specialist="gap_additive"), spec
    )
    assert failures == []
    base = branches["gap"]
    eligible = novel == 0
    assert base.classifier_threshold == np.nextafter(
        np.sort(scores["classifier"].score[eligible])[-8], np.inf
    )
    assert base.specialist_threshold == np.nextafter(
        np.sort(scores["gap"].score[eligible])[-3], np.inf
    )
    assert updated.missing_threshold == np.nextafter(999.0, np.inf)
    assert (
        base.allowed_fp
        == fitted.allowed_fp
        == base.achieved_fp
        == fitted.achieved_fp
        == 10
    )
    np.testing.assert_equal(
        apply_policy(scores, fitted)[0], apply_policy(scores, base)[0]
    )
    assert spec.model_dump() == before


@pytest.mark.parametrize(
    "backend",
    ["reference", pytest.param("official", marks=[pytest.mark.gpu, pytest.mark.slurm])],
)
def test_additive_calibration_evaluation_and_saved_decisions(tmp_path, backend):
    device = "cuda" if backend == "official" else "cpu"
    _, _, system_path, roster_path = detection_bundle(
        tmp_path, backend=backend, additive=True
    )
    original = json.loads(system_path.read_text())
    assert verify_system(original).fraction == 0.25
    calibrated_dir = tmp_path / "calibrated"
    result = assessment(
        system_path,
        link(system_path)["sha256"],
        roster_path,
        calibrated_dir,
        phase="calibration",
        cache_root=tmp_path / "cache",
        device=device,
        chunk_events=1,
    )
    assert result["status"] == "complete"
    updated_path = calibrated_dir / "system.json"
    updated = json.loads(updated_path.read_text())
    policy = verify_system(updated)
    assert updated["schema_version"] == 3
    assert policy.fraction == 0.25
    assert updated["base_policy"]["fraction"] == 0.25
    assert updated["profiles"] == original["profiles"]
    assert updated["classifier"] == original["classifier"]
    assert updated["parallel_gap"]["added_ids"] == original["parallel_gap"]["added_ids"]
    assert (
        updated["parallel_gap"]["missing_threshold"]
        != original["parallel_gap"]["missing_threshold"]
    )
    from graphids.data.events import EventRecording, materialize_events

    roster = AssessmentRoster.model_validate_json(roster_path.read_text())
    rec = roster.records[0].recording
    events = EventRecording(materialize_events(rec, tmp_path / "cache"))
    saved = read_evidence(
        result["evidence"],
        {rec.key: events},
        required_components=("classifier", "gap_additive", "gap_missing"),
    )
    np.testing.assert_equal(
        apply_policy(saved[rec.key], policy)[0],
        apply_policy(saved[rec.key], Policy(**updated["base_policy"]))[0],
    )
    evaluations = [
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
        for size in (1, 3)
    ]
    assert evaluations[0]["aggregate"] == evaluations[1]["aggregate"]
    assert evaluations[0]["aggregate"]["physical_rows"] == 4
    assert evaluations[0]["parallel_gap"] == updated["parallel_gap"]
    assert json.loads(system_path.read_text()) == original
    # Insufficient calibration exposure cannot disable the missing-ID branch.
    sparse = deepcopy(roster)
    lines = Path(rec.path).read_text().splitlines()
    path = tmp_path / "sparse.csv"
    path.write_text("\n".join(lines[:4]) + "\n")
    sparse.records[0].recording = replace(
        rec, key="sparse", session="sparse", path=str(path), sha256=link(path)["sha256"]
    )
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
    )
    assert refused["status"] == "not_ready"
    assert any("gap_missing" in r for r in refused["requirements"])
    assert not (tmp_path / "sparse-result/system.json").exists()


def test_additive_contract_rejects_budget_threshold_and_schema_changes(tmp_path):
    _, _, path, _ = detection_bundle(tmp_path, additive=True)
    original = json.loads(path.read_text())
    for section, field, value in (
        ("base_policy", "fraction", 0.5),
        ("base_policy", "classifier_threshold", 0.9),
        ("parallel_gap", "legacy_threshold", 2),
        ("parallel_gap", "missing_threshold", None),
        ("policy", "specialist_threshold", 0.5),
    ):
        broken = deepcopy(original)
        broken[section][field] = value
        with pytest.raises(ValueError, match="additive"):
            verify_system(broken)
    broken = original | dict(schema_version=2)
    with pytest.raises(ValueError, match="parallel"):
        verify_system(broken)


def test_unapproved_roster_rejects_before_opening_additive_checkpoint(tmp_path):
    _, _, system_path, roster_path = detection_bundle(tmp_path, additive=True)
    system = json.loads(system_path.read_text())
    system["classifier"]["path"] = "/nonexistent/unapproved-weights.ckpt"
    atomic_write_json(system_path, system, allow_nan=False)
    roster = json.loads(roster_path.read_text())
    roster["records"][0]["approved"] = False
    atomic_write_json(roster_path, roster, allow_nan=False)
    result = assessment(
        system_path,
        link(system_path)["sha256"],
        roster_path,
        tmp_path / "not-ready",
        phase="calibration",
        cache_root=tmp_path / "unopened",
        device="cpu",
    )
    assert result["status"] == "not_ready"
    assert not (tmp_path / "unopened").exists()
