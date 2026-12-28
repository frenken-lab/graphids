"""Transfer input parity, sampled history and complete audit receipt coverage."""

import json
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from graphids._fs import atomic_write_json
from graphids.artifacts import link
from graphids.comparison.audit import (
    audit_inputs,
    feature_parity,
    input_distribution,
    prepare_audit,
    publisher_rows,
    replay_prefixes,
    summarize_audit,
)
from graphids.data.context import fit_timing_statistics
from graphids.data.verify import verify_recording
from tests.event_fixtures import comparison_fixture, event_record, model


def test_distribution_sampling_uses_full_recording_predecessors(tmp_path):
    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=2)
    actual = input_distribution(events, ids, statistics, limit=2)
    assert actual["sampled_frames"] == 2
    assert actual["first_seen_fraction"] == 0.5
    assert actual["timing_fallback_fraction"] == 0.5
    assert actual["same_id_gap_seconds"]["median"] == pytest.approx(0.011)
    assert actual["payload_lengths"] == {"0": 1, "7": 1}
    assert actual["elapsed_seconds"]["max"] == pytest.approx(0.02)


def test_feature_parity_covers_boundaries_and_rejects_changed_normalizer(tmp_path):
    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=2)
    net = model(schema_version=2, use_id_gap=True)
    net.timing_ids = torch.tensor(ids)
    net.timing_statistics = torch.tensor(statistics)
    result = feature_parity(events, net, ids, statistics, 2)
    assert result["status"] == "passed"
    assert sum(row["count"] for row in result["spans"]) >= events.count
    net.timing_statistics[:, 1] += 1
    with pytest.raises(ValueError, match="frame features differ"):
        feature_parity(events, net, ids, statistics, 2)


def test_publisher_integer_microseconds_and_original_labels_reach_cache(tmp_path):
    from graphids.data.events import EventRecording, materialize_events
    from graphids.data.mirgu import write_capture
    from graphids.data.recordings import Recording

    raw = tmp_path / "publisher.log"
    raw.write_bytes(
        b"(1698230020.000001) can0 1FFFFFFF#FF 0\n(1698230020.000001) can0 000# 1\n(1698230020.000003) can0 100#00FF 0\n"
    )
    canonical = tmp_path / "canonical.csv"
    with raw.open("rb") as handle:
        write_capture(handle, canonical, verified_normal=False)
    rec = Recording(
        "target",
        "external",
        "anonymous",
        "one-group",
        str(canonical),
        link(canonical)["sha256"],
        "target_attack_test",
        payload_length_verified=True,
        labels_verified=True,
    )
    events = EventRecording(materialize_events(rec, tmp_path / "cache"))
    receipt = verify_recording(events, original_rows=publisher_rows(raw))
    assert receipt["frames"] == 3 and receipt["positive_frames"] == 1
    assert receipt["equal_timestamp_successors"] == 1
    assert events.arrays["ids"][0] == 2**29 - 1


@pytest.mark.gpu
@pytest.mark.slurm
def test_cuda_feature_parity_retains_ties_short_payloads_and_fallback(tmp_path):
    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=2)
    net = model(schema_version=2, use_id_gap=True).cuda()
    net.timing_ids = torch.tensor(ids, device="cuda")
    net.timing_statistics = torch.tensor(statistics, device="cuda")
    assert (
        feature_parity(events, net, ids, statistics, 2, device="cuda")["status"]
        == "passed"
    )


@pytest.mark.slurm
def test_complete_synthetic_audit_preserves_inputs_and_rejects_missing_replay(tmp_path):
    from graphids.comparison.assessment import assess
    from graphids.comparison.study import SharedComparisonConfig, prepare
    from graphids.comparison.training import train
    from graphids.data.events import COLUMNS, EventRecording, materialize_events
    from graphids.data.mirgu import write_capture
    from graphids.data.recordings import CANRecordingManifest, Recording

    config = comparison_fixture(tmp_path)
    cfg = SharedComparisonConfig.model_validate_json(config.read_text()).model_copy(
        update={"methods": ["graph_mamba", "gru", "histogram"], "epochs": 1}
    )
    config.write_text(cfg.model_dump_json())
    study = tmp_path / "study"
    frozen = prepare(config, study)
    reports = {method: train(study, method, 42, "cpu") for method in cfg.methods}
    source = CANRecordingManifest.load(study / "source-manifest.json")
    source_audit = tmp_path / "source-upstream.json"
    atomic_write_json(
        source_audit,
        dict(
            status="complete",
            manifest_sha256=link(study / "source-manifest.json")["sha256"],
            query_recordings={r.key: dict(sha256=r.sha256) for r in source.records},
        ),
    )
    assessment = tmp_path / "assessment"
    assessment.mkdir()
    targets, originals, cache_inputs = [], [], {}
    for normal in (True, False):
        key = "normal" if normal else "attack"
        raw = tmp_path / f"{key}.log"
        raw.write_text(
            "".join(
                f"({200 + i * 0.01:.6f}) can0 00A#{i:02X} {0 if normal else i % 2}\n"
                for i in range(8)
            )
        )
        canonical = tmp_path / f"{key}.csv"
        with raw.open("rb") as handle:
            write_capture(handle, canonical, verified_normal=normal)
        rec = Recording(
            key,
            "set_01",
            "target",
            key,
            str(canonical),
            link(canonical)["sha256"],
            "target_normal_test" if normal else "target_attack_test",
            verified_normal=normal,
            payload_length_verified=True,
            labels_verified=True,
        )
        events = EventRecording(materialize_events(rec, tmp_path / "cache"))
        cache_inputs[key] = dict(
            metadata=link(events.path / "metadata.json"),
            arrays=[link(events.path / f"{name}.npy") for name in COLUMNS],
        )
        originals.append(dict(canonical=link(canonical), raw=link(raw)))
        targets.append(
            dict(
                recording=asdict(rec),
                family="normal" if normal else "spoofing",
                modality="normal" if normal else "injection",
                role="evaluation",
                relationship="held_out_vehicle",
                acquisition_groups=[key],
                approved=True,
                ingestion_reviewed=True,
                prior_use_disclosed=True,
                untouched=False,
            )
        )
    roster = assessment / "assessment-roster.json"
    atomic_write_json(
        roster,
        dict(
            schema_version=1,
            reviewer="synthetic",
            review_evidence=[frozen["config"]],
            source_manifest_digest=source.digest,
            source_groups={r.key: [r.session] for r in source.records},
            records=targets,
        ),
    )
    atomic_write_json(assessment / "cache-inputs.json", dict(records=cache_inputs))
    ingestion = tmp_path / "ingestion.json"
    atomic_write_json(
        ingestion,
        dict(status="complete_format_review_only", errors=[], records=originals),
    )
    for method in cfg.methods:
        assess(
            study,
            method,
            42,
            roster,
            assessment / f"assessment-frozen-{method}",
            "frozen",
            "vehicle",
            None,
            "cpu",
        )
    locked = tmp_path / "protocol.json"
    atomic_write_json(
        locked,
        dict(
            study=link(study / "study.json"),
            models=[
                dict(
                    method=method,
                    seed=42,
                    report=link(study / f"{method}-seed42/report.json"),
                    model=report["model"],
                    timing=report["timing"],
                    source_threshold=report["source_threshold"],
                )
                for method, report in reports.items()
            ],
        ),
    )
    before = {p: link(p) for p in tmp_path.rglob("*.npy")}
    plan_path = tmp_path / "audit-plan.json"
    plan = prepare_audit(study, assessment, ingestion, source_audit, locked, plan_path)
    assert len(plan["records"]) == 10
    with pytest.raises(FileExistsError):
        prepare_audit(study, assessment, ingestion, source_audit, locked, plan_path)
    inputs = tmp_path / "inputs.json"
    result = audit_inputs(plan_path, inputs, workers=1)
    assert result["frames"] == 80 and result["target_predictions"] == 0
    cpu = tmp_path / "cpu.json"
    replay = replay_prefixes(plan_path, cpu, device="cpu")
    assert len(replay["records"]) == 6 and all(
        r["frames"] == 4 for r in replay["records"]
    )
    assert {p: link(p) for p in before} == before
    # The closer must reject absent neural methods; a successful tree receipt
    # cannot certify a complete three-method replay.
    cuda = tmp_path / "cuda.json"
    partial = dict(
        status="passed",
        plan=link(plan_path),
        device="cuda",
        methods=["graph_mamba", "gru"],
        records=[],
    )
    atomic_write_json(cuda, partial)
    with pytest.raises(ValueError, match="complete declared method/recording replay"):
        summarize_audit(plan_path, inputs, cpu, cuda, tmp_path / "summary.json")
    # An altered cache remains a failure receipt and never gets repaired.
    damaged = next(r for r in plan["records"] if r["population"] == "target")
    array_path = tmp_path / "cache" / (damaged["cache"].split("/")[-1]) / "labels.npy"
    values = np.load(array_path, mmap_mode="r+")
    values[0] ^= 1
    values.flush()
    failure = tmp_path / "failed-inputs.json"
    with pytest.raises(ValueError, match="input audit failed"):
        audit_inputs(plan_path, failure, workers=1)
    assert json.loads(failure.read_text())["status"] == "failed"
    assert np.load(array_path)[0] == 1


def test_summary_cannot_certify_missing_inputs_or_different_plan(tmp_path, monkeypatch):
    import graphids.comparison.audit as audit

    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}")
    plan = dict(records=[dict(recording=dict(key="expected"))])
    monkeypatch.setattr(audit, "load_plan", lambda path: plan)
    paths = [tmp_path / name for name in ("inputs.json", "cpu.json", "cuda.json")]
    receipt = dict(status="passed", plan=link(plan_path), records=[])
    for path in paths:
        atomic_write_json(path, receipt)
    with pytest.raises(ValueError, match="complete physical input coverage"):
        summarize_audit(plan_path, *paths, tmp_path / "summary.json")
    changed = deepcopy(receipt)
    changed["plan"]["sha256"] = "0" * 64
    atomic_write_json(paths[0], changed)
    with pytest.raises(ValueError, match="same audit plan"):
        summarize_audit(plan_path, *paths, tmp_path / "summary.json")
