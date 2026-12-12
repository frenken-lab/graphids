"""Independent causality, shared-feature, split-isolation and workflow checks."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from graphids.comparison_assessment import transfer_readiness
from graphids.data.context import fit_timing_statistics
from graphids.data.frame_features import frame_features
from graphids.data.recordings import CANRecordingManifest
from graphids.detection_assessment import AssessmentRoster
from graphids.exp.comparison import SharedComparisonConfig
from graphids.models.causal_gru import CausalGRU
from tests.event_fixtures import event_record, model, write_record


def test_frame_feature_parity_chunks_and_future_invariance(tmp_path):
    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=1)
    net = model(schema_version=2, use_id_gap=True)
    net.timing_ids = torch.as_tensor(ids)
    net.timing_statistics = torch.as_tensor(statistics)
    actual = frame_features(events, 0, events.count, ids, statistics)
    expected = net.fields(events.batch(0, events.count))[0].numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-6)
    chunked = np.concatenate(
        [frame_features(events, i, i + 1, ids, statistics) for i in range(events.count)]
    )
    np.testing.assert_array_equal(actual, chunked)
    # A future payload/label perturbation cannot affect an earlier feature row.
    old = events.arrays
    events.arrays = {k: np.array(v) for k, v in old.items()}
    events.arrays["payload"][4:] = 99
    events.arrays["labels"][:] = 1
    np.testing.assert_array_equal(
        actual[:4], frame_features(events, 0, 4, ids, statistics)
    )
    # Validate the feature layout with explicit numerical fields, independently.
    assert actual.shape == (6, 51)
    np.testing.assert_array_equal(
        actual[0, 16:45], [(0x0C9 >> i) & 1 for i in range(29)]
    )
    assert actual[0, 45] == 7 / 8
    assert actual[0, 46] == actual[0, 47] == 0
    assert actual[0, -1] == 1


def test_gru_causal_streaming_and_recording_state_isolation():
    torch.manual_seed(8)
    net = CausalGRU(width=8, layers=2, dropout=0).eval()
    frames = torch.randn(2, 9, 51)
    with torch.no_grad():
        whole, _ = net(frames)
        first, state = net(frames[:, :4])
        last, _ = net(frames[:, 4:], state)
        torch.testing.assert_close(whole, torch.cat((first, last), dim=1))
        modified = frames.clone()
        modified[:, 4:] *= 100
        changed, _ = net(modified)
        torch.testing.assert_close(whole[:, :4], changed[:, :4])
        alone, _ = net(frames[1:])
        torch.testing.assert_close(whole[1:], alone)
    net.train()
    logits, state = net(frames.requires_grad_())
    logits.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    assert not state.detach().requires_grad


@pytest.mark.gpu
@pytest.mark.slurm
def test_official_graph_and_gru_outputs_states_and_gradients(tmp_path):
    from copy import deepcopy

    from graphids.comparison import forward_chunk
    from tests.event_reference import serial_scan

    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=1)
    net = (
        model(
            "official",
            schema_version=2,
            use_id_gap=True,
            payload_weight=0,
            execution_mode="classifier_only",
        )
        .cuda()
        .eval()
    )
    net.timing_ids = torch.as_tensor(ids, device="cuda")
    net.timing_statistics = torch.as_tensor(statistics, device="cuda")
    oracle = deepcopy(net)
    batch = events.batch(0, events.count).to("cuda")
    optimized, state = forward_chunk(
        "graph_mamba", net, events, 0, events.count, ids, statistics, "cuda"
    )
    expected, expected_states = serial_scan(oracle, [batch])
    torch.testing.assert_close(
        optimized,
        expected[0]["classification_logits"],
        atol=2e-6,
        rtol=2e-5,
    )
    torch.testing.assert_close(
        state.nodes, expected_states[0].nodes, atol=2e-6, rtol=2e-5
    )
    optimized.sum().backward()
    expected[0]["classification_logits"].sum().backward()
    for (name, p), (_, q) in zip(
        net.named_parameters(), oracle.named_parameters(), strict=True
    ):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4, msg=name)
    features = torch.from_numpy(
        frame_features(events, 0, events.count, ids, statistics)
    )[None].cuda()
    gru = CausalGRU(width=8, layers=2, dropout=0).cuda().eval()
    whole, _ = gru(features)
    first, state = forward_chunk("gru", gru, events, 0, 3, ids, statistics, "cuda")
    last, _ = forward_chunk(
        "gru", gru, events, 3, events.count, ids, statistics, "cuda", state
    )
    torch.testing.assert_close(whole[0], torch.cat((first, last)))
    gru.train()
    training_logits, _ = forward_chunk(
        "gru", gru, events, 0, events.count, ids, statistics, "cuda", detach=True
    )
    training_logits.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in gru.parameters()
    )


def roster_fixture(tmp_path):
    src = write_record(tmp_path, key="source", normal=True)
    source = CANRecordingManifest((src,), provenance_reviewed=True)
    cal = replace(
        src,
        key="cal",
        vehicle="unseen",
        session="normal-session",
        role="target_calibration",
        sha256="a" * 64,
        path="/inaccessible/cal.csv",
    )
    normal = replace(
        cal,
        key="normal",
        session="eval-normal",
        role="target_normal_test",
        sha256="b" * 64,
    )
    attack = replace(
        cal,
        key="attack",
        session="eval-attack",
        role="target_attack_test",
        verified_normal=False,
        sha256="c" * 64,
    )
    entries = []
    for rec in (cal, normal, attack):
        entries.append(
            dict(
                recording=asdict(rec),
                family="normal" if rec.verified_normal else "spoofing",
                modality="normal" if rec.verified_normal else "injection",
                role="calibration" if rec.key == "cal" else "evaluation",
                relationship="held_out_vehicle",
                acquisition_groups=[rec.session],
                approved=True,
                ingestion_reviewed=True,
                prior_use_disclosed=True,
                untouched=True,
            )
        )
    roster = AssessmentRoster.model_validate(
        dict(
            source_manifest_digest=source.digest,
            reviewer="synthetic reviewer",
            review_evidence=[dict(path="/inaccessible/evidence.json", sha256="d" * 64)],
            source_groups={src.key: ["source-acquisition"]},
            records=entries,
        )
    )
    return source, roster


def test_transfer_modes_and_overlap_rejected_before_file_access(tmp_path):
    source, roster = roster_fixture(tmp_path)
    for mode in ("frozen", "normal_calibrated"):
        result = transfer_readiness(
            source,
            roster,
            mode=mode,
            axis="vehicle",
            corpus_by_dataset={"set_01": "ctat"},
        )
        assert result["status"] == "ready"
    # Same corpus can be a held-out vehicle but cannot be a held-out corpus.
    assert (
        transfer_readiness(
            source,
            roster,
            mode="frozen",
            axis="corpus",
            corpus_by_dataset={"set_01": "ctat"},
        )["status"]
        == "not_ready"
    )
    roster.records[0].acquisition_groups = ["source-acquisition"]
    assert (
        transfer_readiness(
            source,
            roster,
            mode="normal_calibrated",
            axis="vehicle",
            corpus_by_dataset={"set_01": "ctat"},
        )["status"]
        == "not_ready"
    )
    roster.records[0].acquisition_groups = roster.records[1].acquisition_groups
    result = transfer_readiness(
        source,
        roster,
        mode="normal_calibrated",
        axis="vehicle",
        corpus_by_dataset={"set_01": "ctat"},
    )
    assert result["status"] == "not_ready"
    roster.records = roster.records[1:]
    assert (
        transfer_readiness(
            source,
            roster,
            mode="frozen",
            axis="vehicle",
            corpus_by_dataset={"set_01": "ctat"},
        )["status"]
        == "ready"
    )
    assert (
        transfer_readiness(
            source,
            roster,
            mode="normal_calibrated",
            axis="vehicle",
            corpus_by_dataset={"set_01": "ctat"},
        )["status"]
        == "not_ready"
    )


def comparison_fixture(tmp_path):
    from graphids.data.events import materialize_events

    records = []
    for vehicle_index, vehicle in enumerate(("v1", "v2")):
        for role_index, role in enumerate(("train_query", "val_query")):
            for normal in (False, True):
                offset = 10 * (vehicle_index * 4 + role_index * 2 + int(normal))
                rows = [
                    (offset + i * 0.01, "A", f"{i:02X}", 0 if normal else i % 2)
                    for i in range(8)
                ]
                rec = write_record(
                    tmp_path,
                    key=f"{vehicle}-{role}-{normal}",
                    vehicle=vehicle,
                    role=role,
                    normal=normal,
                    rows=rows,
                )
                records.append(rec)
                materialize_events(rec, tmp_path / "cache")
    target = replace(
        records[0],
        key="reserved",
        vehicle="target",
        role="target_attack_test",
        path="/inaccessible/reserved.csv",
        sha256="e" * 64,
    )
    manifest = asdict(
        CANRecordingManifest(tuple([*records, target]), provenance_reviewed=True)
    )
    manifest["attack_families"] = {
        r.key: "normal" if r.verified_normal else "spoofing" for r in records
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg = SharedComparisonConfig(
        source_manifest=str(path),
        cache_root=str(tmp_path / "cache"),
        datasets=["set_01"],
        corpus_by_dataset={"set_01": "synthetic"},
        epochs=2,
        chunk_events=2,
        effective_batch_events=4,
        width=8,
        layers=1,
        graph_backend="reference",
        tree_iterations=3,
        timing_min_support=1,
    )
    config = tmp_path / "config.json"
    config.write_text(cfg.model_dump_json())
    return config


@pytest.mark.slurm
def test_real_training_workflow_shared_population_and_source_only_access(tmp_path):
    from graphids.comparison_assessment import assess, readiness
    from graphids.exp.comparison import (
        METHODS,
        load_study,
        prepare,
        report_study,
    )
    from graphids.exp.comparison_training import train

    config = comparison_fixture(tmp_path)
    root = tmp_path / "study"
    protocol = prepare(config, root)
    assert len(protocol["population"]) == 8
    assert protocol["approved_evaluation_recordings"] == 0
    load_study(root, verify_data=True)
    not_ready, _ = readiness(
        root, root / "assessment-roster-template.json", "frozen", "vehicle"
    )
    assert not_ready["status"] == "not_ready"
    reports = [train(root, method, 42, "cpu") for method in METHODS]
    assert {r["source_manifest_digest"] for r in reports} == {
        protocol["source_manifest_digest"]
    }
    assert {r["training_known_frames_per_epoch"] for r in reports} == {32}
    assert {r["metrics"]["aggregate"]["frames"] for r in reports} == {32}
    assert report_study(root)["status"] == "complete"
    assert not (root / "histogram-seed42" / "temporary-features").exists()
    target_records = []
    for offset, role, normal in (
        (100, "target_calibration", True),
        (200, "target_normal_test", True),
        (300, "target_attack_test", False),
    ):
        rec = write_record(
            tmp_path,
            key=role,
            vehicle="target",
            role=role,
            normal=normal,
            rows=[
                (offset + i * 0.01, "A", f"{i:02X}", 0 if normal else i % 2)
                for i in range(8)
            ],
        )
        target_records.append(
            dict(
                recording=asdict(rec),
                family="normal" if normal else "spoofing",
                modality="normal" if normal else "injection",
                role="calibration" if role == "target_calibration" else "evaluation",
                relationship="held_out_vehicle",
                acquisition_groups=[rec.session],
                approved=True,
                ingestion_reviewed=True,
                prior_use_disclosed=True,
                untouched=True,
            )
        )
    source = CANRecordingManifest.load(
        root / "source-manifest.json", verify_files=False
    )
    roster = dict(
        schema_version=1,
        source_manifest_digest=source.digest,
        reviewer="synthetic reviewer",
        review_evidence=[protocol["config"]],
        source_groups={r.key: [r.session] for r in source.records},
        records=target_records,
    )
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps(roster))
    for method in METHODS:
        for mode in ("frozen", "normal_calibrated"):
            assessment = tmp_path / f"{method}-{mode}"
            # Frozen assessment must never open even an approved calibration file.
            roster["records"][0]["recording"]["path"] = (
                "/inaccessible/calibration.csv"
                if mode == "frozen"
                else str(tmp_path / "target_calibration.csv")
            )
            roster_path.write_text(json.dumps(roster))
            assess(
                root, method, 42, roster_path, assessment, mode, "vehicle", None, "cpu"
            )
            assessed = json.loads((assessment / "report.json").read_text())
            assert assessed["metrics"]["aggregate"]["frames"] == 16
            assert assessed["status"] == "complete"
            assert sum(r["count"] for r in assessed["coverage"]) == 16
            assert assessed["model"] == next(
                r["model"] for r in reports if r["method"] == method
            )
    # A genuinely distinct synthetic corpus uses the same frozen model too.
    for entry in roster["records"]:
        entry["recording"]["dataset"] = "external"
    roster_path.write_text(json.dumps(roster))
    corpus_path = tmp_path / "corpora.json"
    corpus_path.write_text(
        json.dumps({"set_01": "synthetic", "external": "other-corpus"})
    )
    corpus_output = tmp_path / "corpus-assessment"
    assess(
        root,
        "histogram",
        42,
        roster_path,
        corpus_output,
        "frozen",
        "corpus",
        corpus_path,
        "cpu",
    )
    assert (
        json.loads((corpus_output / "report.json").read_text())["status"] == "complete"
    )
    # Cache corruption invalidates a frozen study instead of silently changing data.
    cache_file = next(iter(protocol["caches"].values()))["artifacts"][1]["path"]
    with open(cache_file, "ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="hash differs"):
        load_study(root, verify_data=True)
