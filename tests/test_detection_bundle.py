"""Export from a real synthetic source study and reject corrupted replay artifacts."""

import json
from dataclasses import asdict
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
import yaml

from graphids.data.events import EventRecording, materialize_events
from graphids.data.recordings import CANRecordingManifest
from graphids.data.representation import CANEventRepresentationConfig
from graphids.detection_assessment import verify_system
from graphids.detection_io import link, read_evidence, verify_link
from graphids.evaluation import EventScores
from scripts.event_detection_additive import additive_report
from scripts.event_detection_bundle import export_bundle
from scripts.event_detection_context import context_report
from scripts.event_detection_refinement import refinement_report
from scripts.event_detection_report import detection_report
from tests.event_fixtures import model, source_dm, write_record


@pytest.mark.parametrize("additive", [False, True])
def test_export_replays_source_and_checkpoint_prefixes_without_refitting(
    tmp_path, monkeypatch, additive
):
    # Stride 4 misses C9 although its 99,999 pairs support the extension.
    dm = source_dm(
        tmp_path,
        representation_cfg=CANEventRepresentationConfig(schema_version=2),
        train_rows=[
            (i * 0.01, "0C9" if i % 2 == 0 else "1F5", "00", 0) for i in range(200000)
        ],
    )
    normal = write_record(
        tmp_path,
        key="normal-validation",
        role="val_query",
        normal=True,
        rows=[
            (1000 + i * 0.01, "0C9" if i % 2 == 0 else "1F5", "00", 0)
            for i in range(100)
        ],
    )
    dm.event_recordings[normal.key] = EventRecording(
        materialize_events(normal, dm.cache_root), local_context=True
    )
    dm.manifest = CANRecordingManifest(
        (*dm.manifest.records, normal), provenance_reviewed=True
    )
    raw = asdict(dm.manifest) | dict(
        attack_families={
            r.key: "normal" if r.verified_normal else "spoofing"
            for r in dm.manifest.records
        }
    )
    Path(dm.manifest_path).write_text(json.dumps(raw))
    net = model(
        schema_version=2,
        use_id_gap=True,
        timing_min_support=1,
        execution_mode="classifier_only",
        payload_weight=0,
    )
    net.prepare_from_datamodule(dm)
    net.eval()
    checkpoint = tmp_path / "synthetic.ckpt"
    saved = dict(
        state_dict=net.state_dict(),
        hyper_parameters=dict(net.hparams),
        epoch=0,
        global_step=0,
        **{"pytorch-lightning_version": pl.__version__},
    )
    net.on_save_checkpoint(saved)
    torch.save(saved, checkpoint)
    config = dict(
        config=dict(
            data=dict(
                manifest_path=str(dm.manifest_path),
                datasets=dm.datasets,
                cache_root=str(dm.cache_root),
            )
        )
    )
    config_path = tmp_path / "configuration.yml"
    config_path.write_text(yaml.safe_dump(config))
    identity = link(checkpoint) | dict(
        configuration=link(config_path), source_manifest_digest=dm.manifest.digest
    )
    writer = EventScores(tmp_path / "saved", heads=("classification",))
    coverage = {}
    for key, events in dm.event_recordings.items():
        if events.recording.role != "val_query":
            continue
        with torch.inference_mode():
            scores, _ = net.stream(events.batch(0, events.count))
        values = np.column_stack(
            [events.arrays[k] for k in ("times", "ids", "labels")]
            + [
                scores["classification_logits"].sigmoid().numpy(),
                np.full(events.count, np.nan),
                np.zeros(events.count),
            ]
        )
        writer.write(values, recording=key, source_digest=events.digest, row_start=0)
        coverage[key] = events.count
    metrics = writer.finish(coverage)
    monkeypatch.setattr(
        "graphids.detection.workflows.studies.selected_suite",
        lambda root, head: (
            config,
            dm.manifest,
            tmp_path / "saved",
            identity,
            metrics,
            [link(tmp_path / "saved/index.json")],
        ),
    )
    study = tmp_path / "source"
    detection_report(tmp_path, study)
    if additive:
        source = json.loads((study / "report.json").read_text())
        chosen = next(
            r
            for r in source["candidates"]
            if r["policy"]["rate"] == 0.0001
            and r["policy"]["specialist"] == "gap"
            and r["policy"]["fraction"] == 0.25
        )
        from graphids.detection_io import write_json

        # Explicit synthetic fixture selection; no real source artifact changes.
        system = json.loads((study / "system.json").read_text())
        system["policy"] = chosen["policy"]
        write_json(study / "system.json", system)
        source["selected"]["0.0001"] = dict(
            identifier=chosen["identifier"], policy=chosen["policy"]
        )
        source["system"] = link(study / "system.json")
        write_json(study / "report.json", source)
        manifest = json.loads((study / "artifact-sha256.json").read_text())
        for name in ("system.json", "report.json"):
            manifest[name] = link(study / name)["sha256"]
        write_json(study / "artifact-sha256.json", manifest)
    source_identity = link(study / "system.json")
    refine = tmp_path / "refinement"
    refinement_report(
        study / "report.json",
        refine,
        report_sha256=link(study / "report.json")["sha256"],
    )
    kwargs = {}
    if additive:
        additive_dir = tmp_path / "additive"
        additive_report(
            refine / "report.json",
            additive_dir,
            refinement_sha256=link(refine / "report.json")["sha256"],
            chunk_events=7,
        )
        kwargs = dict(
            additive_path=additive_dir / "report.json",
            additive_sha256=link(additive_dir / "report.json")["sha256"],
        )
    result = export_bundle(
        refine / "report.json",
        tmp_path / "bundle",
        refinement_sha256=link(refine / "report.json")["sha256"],
        device="cpu",
        chunk_events=7,
        prefix_frames=10,
        **kwargs,
    )
    system = json.loads(verify_link(result["system"]).read_text())
    specialist = "gap_additive" if additive else "gap_parallel"
    assert system["schema_version"] == (3 if additive else 2)
    assert verify_system(system).specialist == specialist
    assert result["source_frames_verified"] == sum(coverage.values())
    assert result["policy_promotion"] is False
    assert system["classifier"] == identity
    assert link(study / "system.json") == source_identity
    assert system["parallel_gap"]["added_ids"] == {"v": [201]}
    validation = {
        key: e
        for key, e in dm.event_recordings.items()
        if e.recording.role == "val_query"
    }
    published = read_evidence(
        system["evidence"],
        validation,
        required_components=("classifier", specialist, "gap_missing"),
    )
    assert sum(len(e[specialist].score) for e in published.values()) == sum(
        coverage.values()
    )
    for name, expected in json.loads(
        (tmp_path / "bundle/artifact-sha256.json").read_text()
    ).items():
        assert link(tmp_path / "bundle" / name)["sha256"] == expected
    if additive:
        context_dir = tmp_path / "payload-context"
        context = context_report(
            tmp_path / "bundle/report.json",
            context_dir,
            report_sha256=link(tmp_path / "bundle/report.json")["sha256"],
            block=7,
        )
        assert len(context["candidates"]) == 3
        assert context["protocol"]["candidate_search"] is False
        for row in context["candidates"]:
            assert row["normal"]["fp"] == context["candidates"][0]["normal"]["fp"]
            assert row["aggregate"]["lost_tp"] == row["aggregate"]["lost_fp"] == 0
        for name, expected in json.loads(
            (context_dir / "artifact-sha256.json").read_text()
        ).items():
            assert link(context_dir / name)["sha256"] == expected
        assert not (context_dir / "system.json").exists()
        # Both declared-hypothesis workflows must publish their protocol before
        # the shared loader can touch source traffic or cache arrays.
        from graphids.detection.workflows import studies

        original_loader = studies.load_source
        for function, parent, name in (
            (studies.context_report, tmp_path / "bundle/report.json", "context-order"),
            (
                studies.calibration_report,
                context_dir / "report.json",
                "calibration-order",
            ),
        ):
            destination = tmp_path / name

            def stop_after_protocol(config, destination=destination, **kwargs):
                assert (
                    json.loads((destination / "protocol.json").read_text())[
                        "policy_promotion"
                    ]
                    is False
                )
                raise RuntimeError("protocol verified before cache access")

            monkeypatch.setattr(studies, "load_source", stop_after_protocol)
            with pytest.raises(RuntimeError, match="protocol verified"):
                function(parent, destination, report_sha256=link(parent)["sha256"])
        monkeypatch.setattr(studies, "load_source", original_loader)
    # A matching top-level report hash cannot hide a changed evidence sidecar.
    report = json.loads((refine / "report.json").read_text())
    evidence_index = json.loads(verify_link(report["added_evidence"]).read_text())
    artifact = evidence_index["records"][0]["components"]["gap_parallel"]
    Path(artifact["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact hash"):
        export_bundle(
            refine / "report.json",
            tmp_path / "bad",
            refinement_sha256=link(refine / "report.json")["sha256"],
            device="cpu",
            chunk_events=7,
            prefix_frames=10,
            **kwargs,
        )
    assert not (tmp_path / "bad/system.json").exists()
