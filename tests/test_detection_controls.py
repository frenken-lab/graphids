"""Frozen vehicle-local profiles, causal predecessors and timing/support invariants."""

from copy import deepcopy

import numpy as np

from graphids.data.context import id_novelty, previous_rows
from graphids.detection.profiles import (
    control_scores,
    payload_fields,
    timing_features,
)
from tests.event_fixtures import frozen_timing_profiles
from tests.event_fixtures import synthetic_events as events


def test_frozen_profiles_keep_numeric_ids_vehicle_local_and_abstain_without_a_vehicle():
    profiles = frozen_timing_profiles()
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
    query.recording.vehicle = "b"
    assert control_scores(query, profiles)["gap"][-1] == np.log1p(0.25 / 20)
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
    profiles = frozen_timing_profiles()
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


def test_ids_without_frozen_timing_support_abstain_even_when_known():
    profiles = frozen_timing_profiles()
    profiles["v"]["ids"] = [10, 11]
    profiles["v"]["timing_ids"] = []
    profiles["v"]["timing_statistics"] = profiles["v"]["timing_statistics"][:2]
    assert profiles["v"]["timing_ids"] == []
    query = events("q", [10, 11, 10, 12], [0] * 4, role="val_query")
    result = control_scores(query, profiles)
    assert result["known_id"].tolist() == [True, True, True, False]
    assert not result["gap_supported"].any()
    assert not result["gap"].any()


def test_same_id_payload_fields_cross_chunks_and_keep_missing_byte_sentinels():
    record = events("record", [10, 11, 10, 10], [0, 255, 1, 0], lengths=[1, 1, 1, 0])
    whole = payload_fields(record, 0, 4)
    part = payload_fields(record, 2, 4)
    for original, sliced in zip(whole, part, strict=True):
        np.testing.assert_array_equal(sliced, original[2:])
    positions, previous, current, valid = whole
    assert positions[:, 0].tolist() == [80, 88, 80, 80]
    assert previous[:, 0].tolist() == [-1, -1, 0, 1]
    assert (previous[:, 1:] == -1).all()
    assert current[:, 0].tolist() == [0, 255, 1, 0]
    assert valid[:, 0].tolist() == [True, True, True, False]
    assert not valid[:, 1:].any()


def test_timing_support_first_seen_and_fallback_follow_checkpoint_tables():
    record = events("timing", [10, 11, 10, 11], [0, 0, 0, 0])
    statistics = np.array([[1, 0, 1, 10], [2, 0, 1, 10], [1, 0, 1, 1]])
    result = timing_features(record, np.array([10]), statistics)
    assert result["first_seen"].tolist() == [True, True, False, False]
    assert result["timing_supported"].tolist() == [False, False, True, False]
    assert result["timing_fallback"].tolist() == [False, False, False, True]
    assert result["timing_clipped"].tolist() == [False, False, True, False]
    np.testing.assert_allclose(result["normalized_gap"], [0, 0, np.log(2), np.log(2)])


def test_frozen_id_novelty_is_vehicle_local_and_query_immutable():
    profiles = {"a": dict(ids=[1]), "b": dict(ids=[2])}
    assert profiles["a"]["ids"] == [1] and profiles["b"]["ids"] == [2]
    for _ in range(2):
        novel, support = id_novelty(np.array([1, 2]), "a", profiles)
        np.testing.assert_array_equal(novel, [False, True])
        assert support.all()
    assert profiles["a"]["ids"] == [1]
    assert not any(a.any() for a in id_novelty(np.array([1, 2]), "new", profiles))
