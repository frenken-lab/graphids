"""Exercise source report publication with real caches and packed predictions."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from graphids.data.events import EventRecording, materialize_events
from graphids.data.recordings import CANRecordingManifest
from graphids.detection_io import link, verify_link
from graphids.evaluation import EventScores
from scripts.event_detection_diagnostics import diagnostics
from scripts.event_detection_refinement import refinement_report
from scripts.event_detection_report import detection_report
from tests.event_fixtures import source_dm, write_record


def test_source_report_reproduces_metrics_and_freezes_policy(tmp_path, monkeypatch):
    dm = source_dm(tmp_path)
    normal = write_record(
        tmp_path,
        key="normal-validation",
        role="val_query",
        normal=True,
        rows=[(200, "0C9", "00", 0), (201, "0C9", "01", 0), (202, "1F5", "02", 0)],
    )
    normal_events = EventRecording(
        materialize_events(normal, dm.cache_root), local_context=True
    )
    dm.event_recordings[normal.key] = normal_events
    manifest = CANRecordingManifest(
        (*dm.manifest.records, normal), provenance_reviewed=True
    )
    families = {
        r.key: "normal" if r.verified_normal else "spoofing" for r in manifest.records
    }
    Path(dm.manifest_path).write_text(
        json.dumps(asdict(manifest) | dict(attack_families=families))
    )
    config = dict(
        config=dict(
            data=dict(
                manifest_path=str(dm.manifest_path),
                datasets=dm.datasets,
                cache_root=str(dm.cache_root),
            )
        )
    )
    directory = tmp_path / "saved-scores"
    writer = EventScores(directory, heads=("classification",))
    for events in dm.event_recordings.values():
        if events.recording.role != "val_query":
            continue
        values = np.column_stack(
            [events.arrays[k] for k in ("times", "ids", "labels")]
            + [
                np.where(events.arrays["labels"] == 1, 0.9, 0.1),
                np.full(events.count, np.nan),
                np.zeros(events.count),
            ]
        )
        writer.write(
            values,
            recording=events.recording.key,
            source_digest=events.digest,
            row_start=0,
        )
    metrics = writer.finish(
        {
            key: e.count
            for key, e in dm.event_recordings.items()
            if e.recording.role == "val_query"
        }
    )
    # Selection is an external completed-suite boundary; cache joins, profile
    # fitting, decision policies, metric reproduction and publication stay real.
    checkpoint = tmp_path / "external-checkpoint"
    checkpoint.write_text("completed suite fixture")
    configuration = tmp_path / "configuration.yml"
    configuration.write_text(yaml.safe_dump(config))
    identity = link(checkpoint) | dict(
        source_manifest_digest=manifest.digest, configuration=link(configuration)
    )
    monkeypatch.setattr(
        "graphids.detection.workflows.studies.selected_suite",
        lambda root, head: (
            config,
            manifest,
            directory,
            identity,
            metrics,
            [link(directory / "index.json")],
        ),
    )
    output = tmp_path / "report"
    result = detection_report(tmp_path, output)
    assert result["status"] == "complete"
    assert result["ranking"]["classifier"]["aggregate"]["frame_ap"] == 1
    system = json.loads(verify_link(result["system"]).read_text())
    assert system["policy"]["specialist"] is None
    assert set(system["comparisons"]) == {"classifier", "classifier_novelty"}
    assert system["source_manifest_digest"] == manifest.digest
    hashes = json.loads((output / "artifact-sha256.json").read_text())
    for name, expected in hashes.items():
        assert link(output / name)["sha256"] == expected
    original_identity = link(output / "system.json")
    diagnostic = diagnostics(
        output / "report.json",
        tmp_path / "diagnostics",
        report_sha256=link(output / "report.json")["sha256"],
    )
    assert diagnostic["frontier"]["recommendation"] is None
    assert sum(
        row["summary"]["physical_rows"] for row in diagnostic["attribution"]
    ) == sum(
        e.count for e in dm.event_recordings.values() if e.recording.role == "val_query"
    )
    assert original_identity == link(output / "system.json")
    refinement = refinement_report(
        output / "report.json",
        tmp_path / "refinement",
        report_sha256=link(output / "report.json")["sha256"],
    )
    assert refinement["status"] == "complete"
    assert refinement["protocol"]["policy_promotion"] is False
    assert refinement["protocol"]["fraction"] == 0
    assert original_identity == link(output / "system.json")
    refined_path = tmp_path / "refinement"
    for name, expected in json.loads(
        (refined_path / "artifact-sha256.json").read_text()
    ).items():
        assert link(refined_path / name)["sha256"] == expected
