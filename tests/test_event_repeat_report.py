"""Independent metric/support oracles and provenance failure cases."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from graphids._fs import file_hash
from graphids.data.recordings import CANRecordingManifest, Recording
from graphids.evaluation import EventScores
from scripts.event_repeat_report import (
    check_saved_metrics,
    checkpoint_manifest,
    comparable_config,
    grouped_report,
    read_predictions,
    source_caches,
)
from scripts.event_source_audit import pinned_path, source_groups
from tests.event_fixtures import source_dm


def test_non_dos_ties_unknowns_and_unsupported_positive_denominators():
    # label, classifier, payload, payload support. The unknown high score must
    # not affect metrics or normal-budget thresholds; one positive lacks payload.
    scores = {
        "normal": np.array([[0, 0.1, 2, 1], [0, 0.4, 2, 1], [-1, 0.99, 99, 0]]),
        "dos": np.array([[1, 0.8, 5, 1], [0, 0.2, 1, 1]]),
        "gear": np.array([[1, 0.3, 4, 1], [1, 0.5, 0, 0], [0, 0.3, 4, 1]]),
    }
    report = grouped_report(
        scores, dict(normal="normal", dos="dos", gear="gear_spoofing"), ["normal"]
    )
    assert report["non_dos"]["classification"]["frame_ap"] == 0.75
    assert report["non_dos"]["physical_rows"] == 6
    assert report["non_dos"]["unknown"] == 1
    assert report["by_family"]["gear_spoofing"]["classification"][
        "frame_ap"
    ] == pytest.approx(5 / 6)
    assert report["recording_macro_ap"] == pytest.approx(11 / 12)
    gear = report["by_recording"]["gear"]
    assert gear["payload"]["frame_ap"] == 0.5
    assert gear["unsupported_payload_positives"] == 1
    point = gear["at_normal_budgets"]["payload"][0]
    assert (
        point["tp"],
        point["fp"],
        point["recall"],
        point["unsupported_positives"],
    ) == (1, 1, 0.5, 1)
    assert report["normal_budget_points"]["payload"][0]["normal_frames"] == 2
    assert report["normal_budget_points"]["payload"][0]["achieved_fp"] == 0
    assert gear["head_disagreement"][0]["positive"] == dict(
        both=0, classifier_only=1, payload_only=1, neither=0
    )
    # All-normal groups retain exposure and do not acquire a manufactured AP.
    assert "frame_ap" not in report["by_family"]["normal"]["classification"]
    expected = {
        f"{head}_{k}": v
        for head in ("classification", "payload")
        for k, v in gear[head].items()
    }
    check_saved_metrics(gear, expected)
    expected["classification_frame_ap"] = 0.99
    with pytest.raises(ValueError, match="do not reproduce"):
        check_saved_metrics(gear, expected)


def score_fixture(tmp_path):
    directory = tmp_path / "scores"
    writer = EventScores(directory)
    records = {}
    for key, labels in (("a", [0, 1, -1]), ("b", [1, 0])):
        arrays = dict(
            times=np.arange(len(labels), dtype=float),
            ids=np.ones(len(labels)),
            labels=np.array(labels),
            lengths=np.ones(len(labels)),
        )
        records[key] = dict(
            recording=SimpleNamespace(role="val_query", payload_length_verified=True),
            digest=key,
            arrays=arrays,
        )
        values = np.column_stack(
            [arrays[name] for name in ("times", "ids", "labels")]
            + [np.full(len(labels), 0.5), np.ones(len(labels)), np.ones(len(labels))]
        )
        writer.write(values, recording=key, source_digest=key, row_start=0)
    writer.finish(dict(a=3, b=2))
    return directory, records


def test_prediction_reader_preserves_unknown_tail_and_rejects_corruption(tmp_path):
    directory, records = score_fixture(tmp_path)
    scores = read_predictions(directory, records)
    assert scores["a"][:, 0].tolist() == [0, 1, -1]
    records["a"]["arrays"]["labels"][1] = 0
    with pytest.raises(ValueError, match="prediction rows differ"):
        read_predictions(directory, records)
    records["a"]["arrays"]["labels"][1] = 1
    records["b"]["recording"].payload_length_verified = False
    with pytest.raises(ValueError, match="prediction rows differ"):
        read_predictions(directory, records)


def test_prediction_reader_rejects_missing_or_duplicate_rows(tmp_path):
    directory, records = score_fixture(tmp_path)
    path = directory / "index.json"
    index = json.loads(path.read_text())
    index["chunks"][1]["recording"] = "a"
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing/duplicate"):
        read_predictions(directory, records)


def test_source_cache_reader_excludes_target_and_checks_source_identity(tmp_path):
    dm = source_dm(tmp_path)
    config = dict(
        config=dict(
            data=dict(
                manifest_path=dm.manifest_path,
                datasets=dm.datasets,
                cache_root=str(dm.cache_root),
            )
        )
    )
    selected = checkpoint_manifest(config)
    assert {r.key for r in selected.records} == {"train", "validation"}
    raw = CANRecordingManifest.load(tmp_path / "manifest.json", verify_files=False)
    assert (
        selected.digest != raw.digest
    )  # Target metadata is outside checkpoint identity.
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["attack_families"] = {r["key"]: "fixture" for r in manifest["records"]}
    manifest_path.write_text(json.dumps(manifest))
    assert set(source_caches(config)) == {"train", "validation"}
    (tmp_path / "train.csv").write_text("modified")
    with pytest.raises(ValueError, match="source recording changed"):
        source_caches(config)


def test_reviewed_group_reconstruction_rejects_cross_role_reuse_and_ignores_targets():
    def recording(key, role):
        return Recording(
            key=key,
            dataset="source",
            vehicle="vehicle",
            session=f"capture-group:{key}",
            path=f"/missing/{key}",
            sha256=key * 64,
            role=role,
        )

    a, b = recording("a", "train_query"), recording("b", "val_query")
    manifest = CANRecordingManifest((a, b), provenance_reviewed=True)
    proof = dict(
        recordings=[
            dict(
                key=r.key,
                path=r.key,
                role=r.role,
                vehicle=r.vehicle,
                acquisition_start=i * 10,
                acquisition_end=i * 10 + 1,
            )
            for i, r in enumerate((a, b))
        ]
        + [
            dict(
                key="target",
                path="/target-must-not-be-opened",
                role="target_attack_test",
            )
        ]
    )
    review = dict(aliases=[["a"], ["b"]], candidate_reuse=[])
    assert set(source_groups(manifest, proof, review)) == {"a", "b"}
    review["candidate_reuse"] = [dict(paths=["a", "b"])]
    with pytest.raises(ValueError, match="identity/group differs"):
        source_groups(manifest, proof, review)
    # Even a manipulated manifest matching the recomputed session cannot hide
    # a group split across train/validation.
    manifest = replace(manifest, records=(a, replace(b, session=a.session)))
    with pytest.raises(ValueError, match="reuse group crosses roles"):
        source_groups(manifest, proof, review)


def test_repeat_comparison_allows_only_seed_and_output_identity_changes():
    base = dict(
        seed=42,
        experiment_name="old",
        git_sha="old",
        config=dict(
            data=dict(manifest_path="old", chunk_events=16384),
            trainer=dict(max_epochs=25),
            model=dict(timing_scope="pooled"),
        ),
    )
    other = json.loads(json.dumps(base))
    other.update(seed=43, experiment_name="new", git_sha="new")
    other["config"]["data"]["manifest_path"] = "relocated"
    assert comparable_config(base) == comparable_config(other)
    other["config"]["trainer"]["max_epochs"] = 26
    assert comparable_config(base) != comparable_config(other)


def test_relocated_upstream_requires_exact_pin_and_content(tmp_path):
    path = tmp_path / "pinned.log"
    path.write_text("original upstream frames")
    original = dict(
        url="https://example.invalid/pinned-commit/log",
        source="vehicle/log",
        repository="curator",
        commit="pinned-commit",
        sha256=file_hash(path),
        download="/old/missing/log",
    )
    replacement = dict(original, download=str(path))
    assert pinned_path(original, {original["url"]: replacement}) == path
    replacement["commit"] = "new-commit"
    with pytest.raises(ValueError, match="identity differs"):
        pinned_path(original, {original["url"]: replacement})
    replacement["commit"] = original["commit"]
    path.write_text("modified frames")
    with pytest.raises(ValueError, match="upstream source changed"):
        pinned_path(original, {original["url"]: replacement})
