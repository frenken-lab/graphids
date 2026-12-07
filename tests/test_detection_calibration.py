"""Independent location/scale oracle, minimum exposure and frozen-score checks."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from graphids.detection import Evidence
from graphids.detection_calibration import (
    ARMS,
    fit_normalization,
    normalize_scores,
    qualify_normalization,
    strata,
)
from graphids.detection_io import link, write_json
from scripts.event_detection_calibration import calibration_report


def record(
    key, ids, lengths, *, role="train_query", normal=True, verified=True, vehicle="v"
):
    return SimpleNamespace(
        recording=SimpleNamespace(
            role=role,
            verified_normal=normal,
            payload_length_verified=verified,
            vehicle=vehicle,
        ),
        arrays=dict(
            ids=np.array(ids), lengths=np.array(lengths), labels=np.zeros(len(ids))
        ),
        digest=key,
        count=len(ids),
    )


def scores(values, support=None):
    values = np.array(values, dtype=float)
    supported = (
        np.ones(len(values), bool) if support is None else np.array(support, bool)
    )
    return {name: Evidence(values, supported) for name in ARMS}


def test_training_oracle_length_groups_floor_and_exact_minimum_exposure():
    # Same ID has two independent payload-length distributions. The third group
    # has just one too few training frames; fourth has insufficient calibration.
    ids = [10] * 2048 + [11] * 1023 + [12] * 1024
    lengths = [1] * 1024 + [2] * 1024 + [1] * 2047
    train = record("train", ids, lengths)
    evidence = {"train": scores([1, 5] * 512 + [9] * 1024 + [2] * 2047)}
    fitted = fit_normalization({"train": train}, evidence)
    one = next(g for g in fitted["groups"] if g["can_id"] == 10 and g["length"] == 1)
    assert (one["train_frames"], one["mean"], one["population_sd"], one["scale"]) == (
        1024,
        3,
        2,
        2,
    )
    two = next(g for g in fitted["groups"] if g["can_id"] == 10 and g["length"] == 2)
    assert (two["mean"], two["population_sd"], two["scale"]) == (9, 0, 0.25)
    calibration = record(
        "normal",
        [10] * 256 + [11] * 128 + [12] * 127,
        [1] * 128 + [2] * 128 + [1] * 255,
        role="val_query",
    )
    # Calibration values cannot change training location/scale.
    profile = qualify_normalization(
        fitted, {"normal": calibration}, {"normal": scores([1e6] * calibration.count)}
    )
    assert not any(g["eligible"] for g in fitted["groups"])
    assert all(g["eligible"] == (g["can_id"] == 10) for g in profile["groups"])
    query = record(
        "query",
        [10, 10, 11, 12, 13, 10],
        [1, 2, 1, 1, 1, 0],
        role="val_query",
        normal=False,
    )
    raw = scores([7, 9.5, 100, 100, 100, 100])
    frozen = deepcopy(profile)
    output = normalize_scores(query, raw, profile)
    for value in output.values():
        np.testing.assert_equal(value.score, [2, 2, 0, 0, 0, 0])
        np.testing.assert_equal(
            value.supported, [True, True, False, False, False, False]
        )
    assert profile == frozen
    query.arrays["labels"][:] = 1
    restored = json.loads(json.dumps(profile))
    for name, value in normalize_scores(query, raw, restored).items():
        np.testing.assert_equal(value.score, output[name].score)
    for attribute, value in (
        ("vehicle", "unknown"),
        ("payload_length_verified", False),
    ):
        previous = getattr(query.recording, attribute)
        setattr(query.recording, attribute, value)
        assert all(
            not e.supported.any()
            for e in normalize_scores(query, raw, profile).values()
        )
        setattr(query.recording, attribute, previous)
    changed = scores([7, 9.5, 999, 999, 999, 999])
    for name, value in normalize_scores(query, changed, profile).items():
        np.testing.assert_equal(value.score[:2], output[name].score[:2])


def test_trusted_cohort_only_recording_pooling_and_calibration_never_counts_attacks():
    a = record("a", [10] * 512, [1] * 512)
    b = record("b", [10] * 512, [1] * 512)
    forbidden = [
        record("x", [10], [1], role="val_query"),
        record("x", [10], [1], normal=False),
        record("x", [10], [1], verified=False),
    ]
    records = {"a": a, "b": b} | {f"x{i}": e for i, e in enumerate(forbidden)}
    # No evidence for forbidden records: accessing it would fail this test.
    profile = fit_normalization(
        records, {"a": scores([1] * 512), "b": scores([5] * 512)}
    )
    assert {g["mean"] for g in profile["groups"]} == {3}
    assert {g["population_sd"] for g in profile["groups"]} == {2}
    assert [r["recording"] for r in profile["training"]] == ["a", "b"]
    attack = record("attack", [10] * 128, [1] * 128, role="val_query", normal=False)
    profile = qualify_normalization(profile, {"attack": attack}, {})
    assert not any(g["eligible"] for g in profile["groups"])
    assert all(g["calibration_frames"] == 0 for g in profile["groups"])
    a.arrays["labels"][0] = 1
    with pytest.raises(ValueError, match="nonnormal"):
        fit_normalization({"a": a}, {"a": scores([1] * 512)})
    a.recording.role = "val_query"
    with pytest.raises(ValueError, match="nonnormal"):
        qualify_normalization(profile, {"a": a}, {})
    with pytest.raises(ValueError, match="training required"):
        fit_normalization({"x": forbidden[0]}, {})


def test_supported_exposure_only_and_collision_free_full_can_ids():
    a = record("a", [0x1FFFFFFE, 0x1FFFFFFF] * 1024, [8, 1] * 1024)
    assert len(np.unique(strata(a))) == 2
    support = np.tile([True, False], 1024)
    profile = fit_normalization({"a": a}, {"a": scores([1] * a.count, support)})
    assert len(profile["groups"]) == 2  # one supported stratum, two arms
    assert {g["can_id"] for g in profile["groups"]} == {0x1FFFFFFE}


def test_non_source_input_rejected_before_output_or_cache_access(tmp_path):
    path = tmp_path / "report.json"
    write_json(path, dict(status="complete", protocol=dict(policy_promotion=True)))
    with pytest.raises(ValueError, match="frozen source"):
        calibration_report(path, tmp_path / "out", report_sha256=link(path)["sha256"])
    assert not (tmp_path / "out").exists()
