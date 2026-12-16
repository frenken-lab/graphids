"""Training isolation, causal predecessors and timing/support invariants."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from graphids.data.context import fit_normal_id_profiles, id_novelty, previous_rows
from graphids.detection.profiles import (
    byte_keys,
    control_scores,
    fit_controls,
    timing_features,
)
from tests.event_fixtures import synthetic_events as events


def test_profiles_use_only_verified_training_and_keep_numeric_ids_vehicle_local():
    a = events("a", [10] * 5, [0] * 5, normal=True)
    b = events("b", [10, 11, 10, 11, 10], [0] * 5, normal=True, vehicle="b")
    b.arrays["times"] *= 10
    forbidden = [
        SimpleNamespace(recording=SimpleNamespace(role=role, verified_normal=flag))
        for role, flag in (
            ("val_query", True),
            ("target_reference", True),
            ("train_query", False),
        )
    ]
    profiles = fit_controls([a, b, *forbidden], min_support=2)
    assert profiles["v"]["ids"] == [10]
    assert profiles["b"]["ids"] == [10, 11]
    assert profiles["v"]["timing_statistics"][2][0] == 1
    assert profiles["b"]["timing_statistics"][2][0] == 20
    query = events("q", [11, 10, 10], [0] * 3, role="val_query")
    query.arrays["times"] = np.array([0.0, 1.0, 1.25])
    result = control_scores(query, profiles)
    assert result["id_novelty"].tolist() == [1, 0, 0]
    assert result["gap_supported"].tolist() == [False, False, True]
    # Independent serial log-gap calculation against the frozen vehicle table.
    scale, center, spread, clip = profiles["v"]["timing_statistics"][2]
    assert result["gap"][-1] == abs(
        (np.log1p(min(0.25, clip) / scale) - center) / spread
    )
    query.recording.vehicle = "unprofiled"
    missing = control_scores(query, profiles)
    for name in (
        "id_novelty",
        "gap",
        "id_novelty_supported",
        "gap_supported",
        "known_id",
    ):
        assert not missing[name].any()


def test_history_is_preceding_only_unknown_labels_still_advance_and_resets():
    train = events("train", [10] * 5, [0] * 5, normal=True)
    profiles = fit_controls([train], min_support=2)
    query = events(
        "query", [10, 11, 10, 10], [0] * 4, role="val_query", labels=[-1, 0, 1, 0]
    )
    original = control_scores(query, profiles)
    assert original["gap_supported"].tolist() == [False, False, True, True]
    modified = deepcopy(query)
    modified.arrays["ids"][3] = 255
    modified.arrays["times"][3] += 10
    modified.arrays["labels"][:] = 1
    modified.arrays["payload"][:] = 255
    modified.previous_rows = previous_rows(modified.arrays["ids"])
    for name, value in original.items():
        np.testing.assert_array_equal(
            control_scores(modified, profiles)[name][:3], value[:3]
        )
    # Independent physical-row oracle, including reset and a tied timestamp.
    query.arrays["times"][3] = query.arrays["times"][2]
    result = control_scores(query, profiles)
    prior = {}
    for row, key in enumerate(query.arrays["ids"]):
        assert result["first_seen"][row] == (key not in prior)
        if key in prior and key == 10:
            scale, center, spread, clip = profiles["v"]["timing_statistics"][2]
            gap = query.arrays["times"][row] - prior[key]
            assert result["gap"][row] == abs(
                (np.log1p(min(gap, clip) / scale) - center) / spread
            )
        prior[key] = query.arrays["times"][row]
    assert control_scores(deepcopy(query), profiles)["first_seen"][0]


def test_low_support_ids_abstain_even_when_present_in_normal_training():
    train = events("train", [10, 11, 10, 10], [0] * 4, normal=True)
    profiles = fit_controls([train], min_support=3)
    assert profiles["v"]["timing_ids"] == []
    query = events("q", [10, 11, 10, 12], [0] * 4, role="val_query")
    result = control_scores(query, profiles)
    assert result["known_id"].tolist() == [True, True, True, False]
    assert not result["gap_supported"].any()
    assert not result["gap"].any()
    with pytest.raises(ValueError, match="min_support"):
        fit_controls([train], min_support=0)
    train.arrays["labels"][0] = 1
    with pytest.raises(ValueError, match="nonnormal"):
        fit_controls([train])


def test_same_id_transition_crosses_chunks_and_respects_lengths_and_provenance():
    record = events("record", [10, 11, 10, 10], [0, 255, 1, 0], lengths=[1, 1, 1, 0])
    whole, valid = byte_keys(record, 0, 4, transition=True)
    part, part_valid = byte_keys(record, 2, 4, transition=True)
    np.testing.assert_array_equal(part, whole[2:])
    np.testing.assert_array_equal(part_valid, valid[2:])
    assert whole[2, 0] == (10 * 8 * 256 + 0) * 256 + 1
    assert valid.sum() == 1
    record.recording.payload_length_verified = False
    assert not byte_keys(record, 0, 4)[1].any()
    assert not byte_keys(record, 0, 4, transition=True)[1].any()


def test_timing_support_first_seen_and_fallback_follow_checkpoint_tables():
    record = events("timing", [10, 11, 10, 11], [0, 0, 0, 0])
    statistics = np.array([[1, 0, 1, 10], [2, 0, 1, 10], [1, 0, 1, 1]])
    result = timing_features(record, np.array([10]), statistics)
    assert result["first_seen"].tolist() == [True, True, False, False]
    assert result["timing_supported"].tolist() == [False, False, True, False]
    assert result["timing_fallback"].tolist() == [False, False, False, True]
    assert result["timing_clipped"].tolist() == [False, False, True, False]
    np.testing.assert_allclose(result["normalized_gap"], [0, 0, np.log(2), np.log(2)])


def test_normal_profiles_are_training_only_vehicle_local_and_query_immutable():
    def record(vehicle, ids, *, role="train_query", normal=True, labels=None):
        return SimpleNamespace(
            recording=SimpleNamespace(
                key=vehicle, vehicle=vehicle, role=role, verified_normal=normal
            ),
            arrays=dict(
                ids=np.array(ids),
                labels=np.zeros(len(ids)) if labels is None else np.array(labels),
            ),
        )

    profiles = fit_normal_id_profiles(
        [
            record("a", [1, 1]),
            record("b", [2]),
            record("a", [3], role="val_query"),
            record("a", [4], role="target_reference"),
            record("a", [5], normal=False),
        ]
    )
    assert profiles["a"]["ids"] == [1] and profiles["b"]["ids"] == [2]
    for _ in range(2):
        novel, support = id_novelty(np.array([1, 2]), "a", profiles)
        np.testing.assert_array_equal(novel, [False, True])
        assert support.all()
    assert profiles["a"]["ids"] == [1]
    assert not any(a.any() for a in id_novelty(np.array([1, 2]), "new", profiles))
    with pytest.raises(ValueError, match="nonnormal labels"):
        fit_normal_id_profiles([record("a", [1], labels=[-1])])
