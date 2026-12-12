"""Independent count/probability oracle, causality and trusted-training checks."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from graphids.artifacts import link
from graphids.data.events import EventRecording, materialize_events
from graphids.detection_context import context_scores, fit_context_profiles
from graphids.detection_io import write_json
from graphids.detection_profiles import fit_payload_profiles, payload_scores
from scripts.event_detection_context import context_report
from tests.event_fixtures import write_record


def events(tmp_path, key, rows, *, normal=True):
    rec = write_record(
        tmp_path,
        key=key,
        normal=normal,
        role="train_query" if normal else "val_query",
        rows=rows,
    )
    return EventRecording(
        materialize_events(rec, tmp_path / "cache"), local_context=True
    )


def test_context_probabilities_match_tuple_count_oracle_and_reset_between_recordings(
    tmp_path,
):
    training = [
        events(
            tmp_path,
            "first",
            [
                (0, "A", "0000", 0),
                (1, "A", "0000", 0),
                (2, "B", "00FF", 0),
                (3, "A", "FFFF", 0),
                (4, "A", "FFFF", 0),
                (5, "A", "0000", 0),
            ],
        ),
        events(tmp_path, "second", [(0, "A", "0000", 0), (1, "A", "0000", 0)]),
    ]
    base = fit_payload_profiles(training)
    profiles = fit_context_profiles(training, base, block=1)
    other = fit_context_profiles(training, base, block=100)
    for k in ("joint_keys", "joint_counts", "context_keys", "context_counts"):
        np.testing.assert_equal(profiles["v"][k], other["v"][k])
    marginal, position, transition, temporal_parent, joint, context = (
        Counter() for _ in range(6)
    )
    for capture in training:
        prior = {}
        for can_id, length, payload in zip(
            capture.arrays["ids"],
            capture.arrays["lengths"],
            capture.arrays["payload"],
            strict=True,
        ):
            current = list(map(int, payload[:length]))
            previous = prior.get(can_id, [])
            for offset, value in enumerate(current):
                state = (can_id, offset)
                position[state] += 1
                marginal[(*state, value)] += 1
                old = previous[offset] if offset < len(previous) else -1
                if old >= 0:
                    temporal_parent[(*state, old)] += 1
                    transition[(*state, old, value)] += 1
                if offset > 0:
                    ctx = (*state, old, current[offset - 1])
                    context[ctx] += 1
                    joint[(*ctx, value)] += 1
            prior[can_id] = current
    encoded = {
        ((int(i) * 8 + int(p)) * 257 + old + 1) * 257 * 256
        + (neighbor + 1) * 256
        + value: n
        for (i, p, old, neighbor, value), n in joint.items()
    }
    assert (
        dict(
            zip(profiles["v"]["joint_keys"], profiles["v"]["joint_counts"], strict=True)
        )
        == encoded
    )
    assert joint[(10, 1, -1, 0, 0)] == 2  # Recording starts never bridge histories.
    query = events(
        tmp_path,
        "query",
        [
            (100, "A", "00FF", 1),
            (101, "A", "FF00", 0),
            (102, "A", "FFFF", ""),
            (103, "B", "FF", 0),
            (104, "C", "0000", 0),
            (105, "A", "", 0),
            (106, "A", "0000", 0),
        ],
        normal=False,
    )
    expected, supported, prior = [], [], {}
    for can_id, length, payload in zip(
        query.arrays["ids"],
        query.arrays["lengths"],
        query.arrays["payload"],
        strict=True,
    ):
        current = list(map(int, payload[:length]))
        previous = prior.get(can_id, [])
        probabilities = []
        trained = bool(current) and all(
            position[(can_id, o)] for o in range(len(current))
        )
        for offset, value in enumerate(current):
            state = (can_id, offset)
            marginal_p = (marginal[(*state, value)] + 1 / 256) / (position[state] + 1)
            old = previous[offset] if offset < len(previous) else -1
            temporal_p = (transition[(*state, old, value)] + 32 * marginal_p) / (
                temporal_parent[(*state, old)] + 32
            )
            ctx = (*state, old, current[offset - 1]) if offset else None
            probabilities.append(
                (joint[(*ctx, value)] + 32 * temporal_p) / (context[ctx] + 32)
                if ctx
                else temporal_p
            )
        expected.append(-np.log(probabilities).mean() if trained else 0)
        supported.append(trained)
        prior[can_id] = current
    frozen = deepcopy(profiles)
    result = context_scores(query, profiles, base, block=1)
    np.testing.assert_allclose(result["byte_context"], expected, rtol=1e-14)
    np.testing.assert_equal(result["supported"], supported)
    historical = payload_scores(query, base)
    np.testing.assert_equal(result["byte_transition"], historical["byte_transition"])
    np.testing.assert_equal(result["supported"], historical["byte_supported"])
    for size in (2, 100):
        alternate = context_scores(query, profiles, base, block=size)
        for key in result:
            np.testing.assert_equal(alternate[key], result[key])
    query.arrays = {k: v.copy() for k, v in query.arrays.items()}
    query.arrays["payload"][4:] = 127
    query.arrays["labels"][:] = 1
    changed = context_scores(query, profiles, base)
    np.testing.assert_equal(changed["byte_context"][:4], result["byte_context"][:4])
    for k in ("joint_keys", "joint_counts", "context_keys", "context_counts"):
        np.testing.assert_equal(profiles["v"][k], frozen["v"][k])


def test_single_byte_backoff_unknown_vehicle_and_untrusted_payload_abstention(tmp_path):
    train = events(tmp_path, "train", [(0, "A", "00", 0), (1, "A", "FF", 0)])
    query = events(
        tmp_path, "query", [(10, "A", "FF", 1), (11, "A", "00", 0)], normal=False
    )
    base = fit_payload_profiles([train])
    profiles = fit_context_profiles([train, query], base)
    result = context_scores(query, profiles, base)
    np.testing.assert_equal(result["byte_context"], result["byte_transition"])
    assert not result["context_complete"].any()
    assert profiles["v"]["recordings"] == ["train"]
    query.recording = replace(query.recording, vehicle="unknown")
    assert not context_scores(query, profiles, base)["supported"].any()
    query.recording = replace(
        query.recording, vehicle="v", payload_length_verified=False
    )
    assert not context_scores(query, profiles, base)["supported"].any()
    altered = deepcopy(base)
    altered["v"]["rows"] += 1
    with pytest.raises(ValueError, match="cohort differs"):
        fit_context_profiles([train], altered)
    train.arrays["labels"] = np.ones(train.count)
    with pytest.raises(ValueError, match="nonnormal"):
        fit_context_profiles([train], base)


def test_extended_can_ids_have_distinct_int64_context_keys(tmp_path):
    train = events(
        tmp_path, "high-ids", [(0, "1FFFFFFE", "FFFF", 0), (1, "1FFFFFFF", "FFFF", 0)]
    )
    base = fit_payload_profiles([train])
    profiles = fit_context_profiles([train], base)
    keys = profiles["v"]["joint_keys"]
    assert keys.dtype == np.int64
    assert len(keys) == len(set(keys)) == 2
    assert 2**56 < keys.max() < np.iinfo(np.int64).max
    assert np.isfinite(context_scores(train, profiles, base)["byte_context"]).all()


def test_context_experiment_rejects_assessment_system_before_profile_or_traffic_access(
    tmp_path,
):
    system, report = tmp_path / "system.json", tmp_path / "report.json"
    write_json(system, dict(stage="calibrated", schema_version=3))
    write_json(report, dict(status="complete", system=link(system)))
    with pytest.raises(ValueError, match="source-only"):
        context_report(
            report, tmp_path / "output", report_sha256=link(report)["sha256"]
        )
    assert not (tmp_path / "output").exists()
