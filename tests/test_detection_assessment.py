"""Locked assessment must separate roles and preserve frozen model behavior."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from graphids.artifacts import link
from graphids.data.recordings import AssessmentRoster
from graphids.detection.assessment import assessment, roster_readiness, score_models
from tests.event_fixtures import detection_bundle, event_record


def test_empty_roster_refuses_before_weights_or_candidate_access(tmp_path):
    _, _, system_path, roster_path = detection_bundle(tmp_path)
    system = json.loads(system_path.read_text())
    system["classifier"]["path"] = "/nonexistent/checkpoint"
    system_path.write_text(json.dumps(system))
    roster = json.loads(roster_path.read_text())
    roster["records"] = []
    roster_path.write_text(json.dumps(roster))
    result = assessment(
        system_path,
        link(system_path)["sha256"],
        roster_path,
        tmp_path / "not-ready",
        phase="evaluation",
        cache_root=None,
    )
    assert result["status"] == "not_ready"
    assert "no approved evaluation recordings" in result["requirements"]


@pytest.mark.parametrize(
    "defect",
    [
        "group",
        "session",
        "content",
        "unapproved",
        "relationship",
        "calibration_target",
        "source_groups",
        "modality",
    ],
)
def test_provenance_gate_rejects_leakage_and_bad_roles(tmp_path, defect):
    _, _, system_path, roster_path = detection_bundle(tmp_path)
    system = json.loads(system_path.read_text())
    raw = json.loads(roster_path.read_text())
    if defect == "group":
        raw["records"][1]["acquisition_groups"] = raw["records"][0][
            "acquisition_groups"
        ]
    elif defect == "session":
        raw["records"][1]["recording"]["session"] = raw["records"][0]["recording"][
            "session"
        ]
    elif defect == "content":
        raw["records"][1]["recording"]["sha256"] = raw["records"][0]["recording"][
            "sha256"
        ]
    elif defect == "unapproved":
        raw["records"][1]["approved"] = False
    elif defect == "relationship":
        raw["records"][1]["relationship"] = "held_out_vehicle"
    elif defect == "calibration_target":
        raw["records"][0]["recording"]["vehicle"] = "unseen"
        raw["records"][0]["relationship"] = "held_out_vehicle"
    elif defect == "modality":
        raw["records"][1]["modality"] = "suppression"
    else:
        raw["source_groups"] = {}
    readiness = roster_readiness(
        system, AssessmentRoster.model_validate(raw), "evaluation"
    )
    assert readiness["status"] == "not_ready"


@pytest.mark.parametrize(
    "backend",
    ["reference", pytest.param("official", marks=[pytest.mark.gpu, pytest.mark.slurm])],
)
def test_complete_calibration_then_evaluation_and_standalone_parity(tmp_path, backend):
    net, _, system_path, roster_path = detection_bundle(tmp_path, backend=backend)
    device = "cuda" if backend == "official" else "cpu"
    identity = link(system_path)
    calibrated_dir = tmp_path / "calibrated"
    calibrated = assessment(
        system_path,
        identity["sha256"],
        roster_path,
        calibrated_dir,
        phase="calibration",
        cache_root=tmp_path / "assessment-cache",
        device=device,
        chunk_events=1,
    )
    assert calibrated["status"] == "complete"
    updated = calibrated_dir / "system.json"
    evaluated = assessment(
        updated,
        link(updated)["sha256"],
        roster_path,
        tmp_path / "evaluated",
        phase="evaluation",
        cache_root=tmp_path / "assessment-cache",
        device=device,
        chunk_events=2,
    )
    assert evaluated["status"] == "complete"
    assert evaluated["aggregate"]["physical_rows"] == 3
    assert evaluated["aggregate"]["positives"] == 1
    assert set(evaluated["comparisons"]) == {"classifier", "classifier_novelty"}
    assert "gained_tp" in evaluated["aggregate"]
    assert evaluated["by_relationship"]["known_vehicle"]["physical_rows"] == 3
    assert not evaluated["normal_exposure_hours"]
    original, changed = (
        json.loads(system_path.read_text()),
        json.loads(updated.read_text()),
    )
    assert original["classifier"] == changed["classifier"]
    assert original["profiles"] == changed["profiles"]
    assert original["policy"]["specialist"] == changed["policy"]["specialist"]
    # Same weights, physical history and independently scored recordings.
    _, events = event_record(tmp_path, key="parity", local_context=True)
    net.to(device).eval()
    output, _ = net.stream(events.batch(0, events.count).to(device))
    directory = tmp_path / "parity-scores"
    directory.mkdir()
    scored = score_models(dict(classifier=net), events, directory, chunk_events=2)
    np.testing.assert_allclose(
        scored["classifier"].score,
        output["classification_logits"].sigmoid().cpu().numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    buffers = {k: v.clone() for k, v in net.named_buffers()}
    directory = tmp_path / "parity-repeat"
    directory.mkdir()
    repeated = score_models(dict(classifier=net), events, directory, chunk_events=3)
    np.testing.assert_allclose(
        repeated["classifier"].score, scored["classifier"].score, rtol=1e-5, atol=1e-6
    )
    assert all(torch.equal(v, buffers[k]) for k, v in net.named_buffers())
    altered = deepcopy(json.loads(roster_path.read_text()))
    altered["records"][1]["untouched"] = False
    roster_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="frozen calibration roster"):
        assessment(
            updated,
            link(updated)["sha256"],
            roster_path,
            tmp_path / "changed",
            phase="evaluation",
            cache_root=None,
        )


def test_changed_bundle_hash_and_profile_files_are_rejected(tmp_path):
    _, _, system_path, roster_path = detection_bundle(tmp_path)
    expected = link(system_path)["sha256"]
    system = json.loads(system_path.read_text())
    system["policy"]["classifier_threshold"] = 0.1
    system_path.write_text(json.dumps(system))
    with pytest.raises(ValueError, match="artifact hash"):
        assessment(
            system_path,
            expected,
            roster_path,
            tmp_path / "changed",
            phase="evaluation",
            cache_root=None,
        )
    # A valid system-file hash cannot hide changes to a nested profile artifact.
    profiles = json.loads(Path(system["profiles"]["path"]).read_text())
    artifact = next(iter(profiles["payload"].values()))["artifact"]
    Path(artifact["path"]).write_bytes(b"changed sparse counts")
    with pytest.raises(ValueError, match="artifact hash"):
        assessment(
            system_path,
            link(system_path)["sha256"],
            roster_path,
            tmp_path / "changed-profile",
            phase="evaluation",
            cache_root=None,
            prepare=True,
        )
