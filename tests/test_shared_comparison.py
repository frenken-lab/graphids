"""Independent causality, shared-feature, split-isolation and workflow checks."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from graphids.comparison.assessment import transfer_readiness
from graphids.comparison.study import SharedComparisonConfig
from graphids.data.context import fit_timing_statistics
from graphids.data.frame_features import frame_features
from graphids.data.recordings import AssessmentRoster, CANRecordingManifest
from graphids.models.causal_gru import CausalGRU
from tests.event_fixtures import comparison_fixture, event_record, model, write_record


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


@pytest.mark.parametrize("method", ["gru", "graph_mamba"])
def test_prefix_scoring_matches_full_chunks_and_resets_recording_state(
    tmp_path, method
):
    from graphids.comparison.execution import score_recording
    from graphids.comparison.study import build_neural

    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=1)
    cfg = SharedComparisonConfig(
        source_manifest="unused",
        cache_root="unused",
        datasets=["set_01"],
        corpus_by_dataset={"set_01": "synthetic"},
        width=8,
        layers=1,
        dropout=0,
        chunk_events=2,
        effective_batch_events=4,
        graph_backend="reference",
    )
    torch.manual_seed(17)
    net = build_neural(method, cfg, ids, statistics, "cpu")
    full = score_recording(method, net, events, cfg, ids, statistics, "cpu")
    prefix = score_recording(
        method, net, events, cfg, ids, statistics, "cpu", row_limit=4
    )
    np.testing.assert_array_equal(prefix, full[:4])
    np.testing.assert_array_equal(
        score_recording(method, net, events, cfg, ids, statistics, "cpu"), full
    )
    assert prefix.dtype == np.float32


@pytest.mark.parametrize("field", ["recording", "digest", "row_start", "count"])
def test_saved_scores_cannot_be_reassigned_to_different_physical_rows(tmp_path, field):
    from graphids.comparison.execution import load_scores, save_scores

    _, events = event_record(tmp_path)
    values = np.linspace(0, 1, events.count, dtype=np.float32)
    coverage = save_scores(
        tmp_path / "scores",
        {events.recording.key: events},
        {events.recording.key: values},
    )[0]
    loaded = load_scores(coverage, events)
    np.testing.assert_array_equal(loaded, values)
    assert not loaded.flags.writeable
    coverage[field] = (
        "other" if field in ("recording", "digest") else coverage[field] + 1
    )
    with pytest.raises(ValueError, match="score row identity"):
        load_scores(coverage, events)


@pytest.mark.parametrize("defect", ["nonfinite", "dtype", "count"])
def test_saved_score_reader_checks_values_beyond_artifact_hash(tmp_path, defect):
    from graphids.artifacts import link
    from graphids.comparison.execution import load_scores

    _, events = event_record(tmp_path)
    values = np.zeros(events.count, dtype=np.float32)
    if defect == "nonfinite":
        values[-1] = np.nan
    elif defect == "dtype":
        values = values.astype(np.float64)
    else:
        values = values[:-1]
    path = tmp_path / "scores.npy"
    np.save(path, values)
    coverage = dict(
        recording=events.recording.key,
        digest=events.digest,
        row_start=0,
        count=events.count,
        artifact=link(path),
    )
    with pytest.raises(ValueError, match="finite aligned float32"):
        load_scores(coverage, events)


def test_corpus_metrics_pool_vehicles_and_exclude_dos_from_primary_endpoint(tmp_path):
    from graphids.comparison.execution import population_metrics
    from graphids.metrics import frame_metrics

    _, first = event_record(tmp_path, key="first")
    _, second = event_record(tmp_path, key="second")
    _, other = event_record(tmp_path, key="other")
    other.recording = replace(other.recording, dataset="external")
    records = dict(first=first, second=second, other=other)
    scores = dict(
        first=np.array([0.2, 0.9, 0.3, 0.4, 0.1, 0.1]),
        second=np.array([0.9, 0.1, 0.3, 0.4, 0.1, 0.1]),
        other=np.array([0.6, 0.7, 0.3, 0.4, 0.1, 0.1]),
    )
    actual = population_metrics(
        records,
        scores,
        dict(first="spoofing", second="dos", other="spoofing"),
        corpus_by_dataset={"set_01": "ctat", "external": "hcrl"},
        thresholds={"v": 0.5},
    )
    expected = frame_metrics(
        np.r_[scores["first"], scores["second"]],
        np.r_[first.arrays["labels"], second.arrays["labels"]],
    )
    assert actual["by_corpus"]["ctat"]["frame_ap"] == expected["frame_ap"]
    assert actual["by_corpus"]["ctat"]["non_dos"] == frame_metrics(
        scores["first"], first.arrays["labels"]
    )
    assert actual["by_corpus"]["hcrl"]["frames"] == 6
    assert actual["by_corpus"]["ctat"]["operating_point"]["fp"] == 1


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


def test_matched_graph_control_initialization_and_graph_gradient(tmp_path):
    from graphids.comparison.execution import forward_chunk
    from graphids.comparison.study import build_neural

    _, events = event_record(tmp_path, normal=True, local_context=True)
    ids, statistics = fit_timing_statistics([events], min_support=1)
    cfg = SharedComparisonConfig(
        source_manifest="unused",
        cache_root="unused",
        datasets=["synthetic"],
        corpus_by_dataset={"synthetic": "synthetic"},
        width=8,
        layers=1,
        dropout=0,
        graph_backend="reference",
        timing_min_support=1,
    )
    nets = []
    for method in ("graph_mamba", "graph_mamba_no_graph"):
        torch.manual_seed(42)
        nets.append(build_neural(method, cfg, ids, statistics, "cpu"))
    # The flag changes readout only, keeping every initial parameter identical.
    for key, value in nets[0].state_dict().items():
        torch.testing.assert_close(value, nets[1].state_dict()[key], rtol=0, atol=0)
    outputs = []
    for method, net in zip(("graph_mamba", "graph_mamba_no_graph"), nets, strict=True):
        logits, _ = forward_chunk(
            method, net, events, 0, events.count, ids, statistics, "cpu"
        )
        logits.sum().backward()
        outputs.append(logits)
    assert not torch.equal(*outputs)
    assert nets[0].query.weight.grad is not None
    assert nets[1].query.weight.grad is None
    assert nets[1].classifier.weight.grad is not None


@pytest.mark.gpu
@pytest.mark.slurm
def test_official_graph_and_gru_outputs_states_and_gradients(tmp_path):
    from copy import deepcopy

    from graphids.comparison.execution import forward_chunk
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


@pytest.mark.slurm
def test_real_training_workflow_shared_population_and_source_only_access(tmp_path):
    from graphids.comparison.assessment import assess, readiness
    from graphids.comparison.study import (
        METHODS,
        load_study,
        prepare,
        report_study,
    )
    from graphids.comparison.training import train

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
    for report in reports:
        assert (
            report["metrics"]["by_corpus"]["synthetic"]["frame_ap"]
            == report["metrics"]["aggregate"]["frame_ap"]
        )
        assert (
            report["metrics"]["by_corpus"]["synthetic"]["operating_point"]["tp"]
            == report["metrics"]["aggregate_operating_point"]["tp"]
        )
    assert report_study(root)["status"] == "complete"
    assert not (root / "histogram-seed42" / "temporary-features").exists()
    from graphids.comparison.reporting import summarize_source

    summary = summarize_source(root, tmp_path / "source-summary.json")
    assert summary["status"] == "complete"
    assert set(summary["complete_method_summaries"]) == set(METHODS)
    assert summary["declared_seeds"] == [42]
    assert (
        summary["complete_method_summaries"]["graph_mamba"]["endpoints"]["non_dos_ap"][
            "sample_sd"
        ]
        is None
    )
    graph = next(r for r in reports if r["method"] == "graph_mamba")
    control = next(r for r in reports if r["method"] == "graph_mamba_no_graph")
    assert summary["paired_graph_differences"]["graph_mamba_no_graph"]["per_seed"][0][
        "non_dos_ap"
    ] == pytest.approx(
        graph["metrics"]["non_dos"]["frame_ap"]
        - control["metrics"]["non_dos"]["frame_ap"]
    )
    # A missing report must not turn an unfinished seed set into a summary.
    gru_report = root / "gru-seed42/report.json"
    held_report = gru_report.with_suffix(".held")
    gru_report.rename(held_report)
    try:
        partial = summarize_source(root, tmp_path / "partial-summary.json")
        assert partial["status"] == "incomplete"
        assert "gru" not in partial["complete_method_summaries"]
        assert "gru" not in partial["paired_graph_differences"]
    finally:
        held_report.rename(gru_report)
    original = gru_report.read_bytes()
    altered = json.loads(original)
    altered["metrics"]["aggregate_operating_point"]["fp"] += 1
    gru_report.write_text(json.dumps(altered))
    try:
        with pytest.raises(ValueError, match="source metric differs"):
            summarize_source(root, tmp_path / "dishonest-summary.json")
    finally:
        gru_report.write_bytes(original)
    assert not (tmp_path / "dishonest-summary.json").exists()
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
    from graphids.artifacts import link
    from graphids.comparison.uncertainty import analyze_assessments

    locked_path = tmp_path / "locked.json"
    locked_path.write_text(
        json.dumps(
            dict(
                study=link(root / "study.json"),
                source_manifest_digest=source.digest,
                models=[
                    dict(
                        method=r["method"],
                        report=link(root / f"{r['method']}-seed42/report.json"),
                        model=r["model"],
                        timing=r["timing"],
                        source_threshold=r["source_threshold"],
                    )
                    for r in reports
                    if r["method"] != "graph_mamba_no_graph"
                ],
                uncertainty=dict(
                    bootstrap_seed=20261212,
                    resamples=100,
                    minimum_acquisitions_for_ci=5,
                ),
            )
        )
    )
    assessment_paths = {
        m: tmp_path / f"{m}-normal_calibrated"
        for m in ("graph_mamba", "gru", "histogram")
    }
    uncertainty = analyze_assessments(
        root, roster_path, locked_path, assessment_paths, tmp_path / "uncertainty.json"
    )
    assert uncertainty["status"] == "insufficient_acquisition_support"
    assert uncertainty["acquisitions"] == 2
    from graphids.data.events import materialize_events

    target_rec = target_records[1]["recording"]
    from graphids.data.recordings import Recording

    cache = materialize_events(Recording(**target_rec), tmp_path / "cache")
    labels = np.load(cache / "labels.npy", mmap_mode="r+")
    labels[0] = 1
    labels.flush()
    with pytest.raises(ValueError, match="cache labels differ"):
        analyze_assessments(
            root,
            roster_path,
            locked_path,
            assessment_paths,
            tmp_path / "invalid-labels.json",
        )
    labels[0] = 0
    labels.flush()
    # Hash-bound coverage detects score tampering before publishing any interval.
    coverage = json.loads((assessment_paths["gru"] / "report.json").read_text())[
        "coverage"
    ]
    with open(coverage[0]["artifact"]["path"], "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="hash differs"):
        analyze_assessments(
            root, roster_path, locked_path, assessment_paths, tmp_path / "invalid.json"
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
