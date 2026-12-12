"""Original-alert retention and frozen-source composition without fitting."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from graphids.artifacts import link, verify_link
from graphids.data.events import EventRecording, materialize_events
from graphids.data.recordings import CANRecordingManifest
from graphids.detection import Evidence, Policy, describe_policy, parallel_gap_evidence
from graphids.detection_io import (
    flatten,
    save_evidence,
    save_normal_profiles,
    statistical_evidence,
    write_json,
)
from graphids.detection_profiles import (
    control_scores,
    extend_timing_support,
    fit_controls,
    fit_payload_profiles,
)
from scripts.event_detection_additive import additive_report
from tests.event_fixtures import source_dm, write_record


@pytest.fixture
def source_reports(tmp_path):
    dm = source_dm(tmp_path)
    for key, normal, rows in (
        (
            "normal-validation",
            True,
            [(1000, "1F5", "00", 0), (1000.011, "1F5", "00", 0)],
        ),
        (
            "injection",
            False,
            [
                (2000, "1F5", "00", 0),
                (2000.000001, "1F5", "FF", 1),
                (2000.000002, "1F5", "00", 0),
            ],
        ),
    ):
        rec = write_record(
            tmp_path, key=key, role="val_query", normal=normal, rows=rows
        )
        dm.event_recordings[key] = EventRecording(
            materialize_events(rec, dm.cache_root), local_context=True
        )
    raw = CANRecordingManifest.load(dm.manifest_path, verify_files=False)
    manifest = CANRecordingManifest(
        (
            *raw.records,
            *(
                e.recording
                for k, e in dm.event_recordings.items()
                if k in ("normal-validation", "injection")
            ),
        ),
        provenance_reviewed=True,
    )
    # Keep the inaccessible target in the manifest: no source analysis may open it.
    Path(dm.manifest_path).write_text(
        json.dumps(
            asdict(manifest)
            | dict(
                attack_families={
                    r.key: "normal" if r.verified_normal else "spoofing"
                    for r in manifest.records
                }
            )
        )
    )
    source_manifest = CANRecordingManifest(
        tuple(r for r in manifest.records if r.role.startswith(("train_", "val_"))),
        provenance_reviewed=True,
    )
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        yaml.safe_dump(
            dict(
                config=dict(
                    data=dict(
                        manifest_path=str(dm.manifest_path),
                        datasets=dm.datasets,
                        cache_root=str(dm.cache_root),
                    )
                )
            )
        )
    )
    legacy = fit_controls(dm.event_recordings.values(), min_support=2)
    assert legacy["v"]["timing_ids"] == [201]
    extended = extend_timing_support(
        dm.event_recordings.values(), legacy, min_support=1
    )
    extension_path = tmp_path / "extended.json"
    write_json(extension_path, extended)
    payload = fit_payload_profiles(dm.event_recordings.values())
    records = {
        k: e for k, e in dm.event_recordings.items() if e.recording.role == "val_query"
    }
    original = Policy(
        novelty=True,
        specialist="gap",
        fraction=0.25,
        classifier_threshold=0.6,
        specialist_threshold=100,
        normal_frames=2,
    )
    branch = Policy(
        novelty=True,
        specialist="gap_missing",
        classifier_threshold=0.5,
        specialist_threshold=0.2,
        normal_frames=2,
    )
    legacy_branch = Policy(
        novelty=True,
        specialist="gap",
        classifier_threshold=0.5,
        specialist_threshold=64,
        normal_frames=2,
    )
    conservative = Policy(
        novelty=True,
        specialist="gap_parallel",
        classifier_threshold=0.5,
        specialist_threshold=1,
        normal_frames=2,
    )
    original_evidence, added, full = {}, {}, {}
    for k, e in records.items():
        components = statistical_evidence(e, legacy, payload)
        components["classifier"] = Evidence(
            np.array([0.1, 0.8, 0.1, 0.1, 0.55, 0.1])
            if k == "validation"
            else np.array([0.8, 0.1, 0.1])
            if k == "injection"
            else np.full(e.count, 0.1),
            np.ones(e.count, bool),
        )
        values = control_scores(e, extended)
        missing = Evidence(
            values["gap"], values["gap_supported"] & np.isin(e.arrays["ids"], [501])
        )
        parallel = parallel_gap_evidence(components["gap"], missing, 64, 0.2)
        original_evidence[k] = components
        added[k] = dict(gap_missing=missing, gap_parallel=parallel)
        full[k] = components | added[k]
    evidence_index = save_evidence(tmp_path / "evidence", records, original_evidence)
    added_index = save_evidence(tmp_path / "added", records, added)
    scores, labels, vehicles, keys, normal = flatten(records, full)
    families = np.where(normal, "normal", "spoofing")
    original_counts = describe_policy(
        scores, original, labels, families, vehicles, keys, normal
    )
    conservative_counts = describe_policy(
        scores, conservative, labels, families, vehicles, keys, normal
    )
    # No checkpoint or training operation is needed for saved-score composition.
    system_path = tmp_path / "system.json"
    write_json(
        system_path,
        dict(
            stage="source_diagnostic",
            policy=asdict(original),
            classifier=dict(configuration=link(config_path)),
            source_manifest_digest=source_manifest.digest,
            evidence=evidence_index,
            profiles=save_normal_profiles(tmp_path / "profiles", legacy, payload),
        ),
    )
    source_path = tmp_path / "source.json"
    write_json(
        source_path,
        dict(
            status="complete",
            system=link(system_path),
            selected={
                "0.0001": dict(identifier=original.identifier, policy=asdict(original))
            },
            candidates=[original_counts],
        ),
    )
    refinement_path = tmp_path / "refinement.json"
    write_json(
        refinement_path,
        dict(
            status="complete",
            protocol=dict(
                source_report=link(source_path),
                parent_system=link(system_path),
                policy_promotion=False,
                post_hoc_source_analysis=True,
            ),
            parent_evidence=evidence_index,
            added_evidence=added_index,
            extended_timing_profiles=link(extension_path),
            parallel_branch_calibration=dict(
                gap=asdict(legacy_branch), gap_missing=asdict(branch)
            ),
            candidates=[conservative_counts],
        ),
    )
    return refinement_path, system_path, source_path


@pytest.mark.parametrize("chunk_events", [1, 7])
def test_replay_adds_missing_id_alerts_and_preserves_original_true_and_false_alerts(
    tmp_path, source_reports, chunk_events
):
    refinement, system, source = source_reports
    before = [link(p) for p in source_reports]
    output = tmp_path / "result"
    result = additive_report(
        refinement,
        output,
        refinement_sha256=link(refinement)["sha256"],
        chunk_events=chunk_events,
    )
    original, conservative, combined = result["candidates"]
    assert combined["non_dos"]["gained_tp"] == 1
    assert combined["aggregate"]["gained_fp"] == 1
    assert combined["aggregate"]["lost_tp"] == combined["aggregate"]["lost_fp"] == 0
    assert combined["normal"]["fp"] == original["normal"]["fp"] == 0
    assert combined["policy"]["classifier_threshold"] == 0.6
    assert conservative["policy"]["classifier_threshold"] == 0.5
    assert combined["policy"]["fraction"] == 0.25
    assert all(v["lost_alerts"] == 0 for v in result["verification"])
    assert result["source_frames_verified"] == 11
    assert result["normal_missing_branch_supported_frames"] == 1
    assert combined["identifier"] in result["retention"]["recording_retaining"]
    assert (
        result["retention"]["recording_retaining_improvements"] == []
    )  # FP increases.
    assert not (output / "system.json").exists()
    assert [link(p) for p in source_reports] == before
    for name, expected in json.loads(
        (output / "artifact-sha256.json").read_text()
    ).items():
        assert link(output / name)["sha256"] == expected
    # Saved decision rows remain aligned and include distinct original/added reasons.
    decisions = json.loads((output / "decisions/index.json").read_text())["records"]
    injection = [d for d in decisions if d["recording"] == "injection"]
    expected = [[True, False, False], [True, True, True], [True, True, True]]
    for row, wanted in zip(injection, expected, strict=True):
        actual = np.load(verify_link(row["artifact"]))
        np.testing.assert_equal(actual[:, 0], wanted)


def test_frozen_evidence_corruption_is_rejected_after_protocol_before_report(
    tmp_path, source_reports
):
    refinement, _, _ = source_reports
    added = json.loads(
        verify_link(json.loads(refinement.read_text())["added_evidence"]).read_text()
    )
    Path(added["records"][0]["components"]["gap_missing"]["path"]).write_bytes(
        b"corrupt"
    )
    output = tmp_path / "corrupt"
    with pytest.raises(ValueError, match="hash differs"):
        additive_report(
            refinement, output, refinement_sha256=link(refinement)["sha256"]
        )
    assert (output / "protocol.json").exists()
    assert not (output / "report.json").exists()


def test_wrong_parent_evidence_is_rejected_before_source_access(
    tmp_path, source_reports
):
    refinement, _, _ = source_reports
    report = json.loads(refinement.read_text())
    report["parent_evidence"]["sha256"] = "0" * 64
    write_json(refinement, report)
    with pytest.raises(ValueError, match="exact source-only"):
        additive_report(
            refinement, tmp_path / "wrong", refinement_sha256=link(refinement)["sha256"]
        )
    assert not (tmp_path / "wrong").exists()


def test_branch_disabled_threshold_is_rejected_without_refitting(
    tmp_path, source_reports
):
    refinement, _, _ = source_reports
    report = json.loads(refinement.read_text())
    report["parallel_branch_calibration"]["gap_missing"]["specialist_threshold"] = None
    write_json(refinement, report)
    with pytest.raises(ValueError, match="incompatible original"):
        additive_report(
            refinement,
            tmp_path / "disabled",
            refinement_sha256=link(refinement)["sha256"],
        )
