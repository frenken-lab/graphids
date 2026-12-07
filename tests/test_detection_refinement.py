"""Rare-ID sampling, frozen-profile extension, and causal corroboration oracles."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from graphids.data.context import previous_rows
from graphids.detection import Evidence, parallel_gap_evidence
from graphids.detection_diagnostics import (
    audit_timing_support,
    corroborate_early_gap,
)
from graphids.detection_profiles import (
    control_scores,
    extend_timing_support,
    fit_controls,
)


def training_events(ids, *, key="normal", role="train_query", times=None):
    ids = np.asarray(ids, dtype=np.int64)
    return SimpleNamespace(
        count=len(ids),
        digest=key,
        recording=SimpleNamespace(
            key=key, role=role, verified_normal=True, vehicle="v"
        ),
        arrays=dict(
            ids=ids,
            times=np.arange(len(ids), dtype=float)
            if times is None
            else np.asarray(times),
            labels=np.zeros(len(ids), dtype=np.int8),
        ),
        previous_rows=previous_rows(ids),
    )


def test_global_stride_blind_spot_is_audited_and_extended_without_changing_old_fit():
    # Global stride 4 observes only ID 20, although both IDs have 99,999 pairs.
    events = training_events(np.tile([10, 20], 100000))
    profiles = fit_controls([events])
    original = deepcopy(profiles)
    assert profiles["v"]["timing_ids"] == [20]
    audit = audit_timing_support([events], profiles)
    missing, supported = audit
    assert missing["physical_pairs"] == 99999
    assert missing["sampled_pairs"] == 0
    assert missing["support_status"] == "sampling_limited"
    assert supported["support_status"] == "supported"
    extended = extend_timing_support([events], profiles, max_pairs_per_recording=50)
    assert profiles == original
    assert extended["v"]["timing_ids"] == [10, 20]
    assert (
        extended["v"]["timing_statistics"][:2] == profiles["v"]["timing_statistics"][:2]
    )
    assert (
        extended["v"]["timing_statistics"][3] == profiles["v"]["timing_statistics"][2]
    )
    # Independent constant-gap oracle: scale=2, median=log(2), IQR fallback=1, clip=2.
    np.testing.assert_equal(extended["v"]["timing_statistics"][2], [2, np.log(2), 1, 2])
    scores = control_scores(events, extended)
    assert not scores["gap_supported"][:2].any()
    assert scores["gap_supported"][2:].all()
    np.testing.assert_equal(scores["gap"], np.zeros(events.count))
    assert fit_controls([events]) == original


def test_extension_counts_resets_and_ignores_validation_even_with_attack_labels():
    first = training_events([10] * 16, key="first")
    second = training_events([10] * 16, key="second")
    val = training_events([10] * 1000, key="validation", role="val_query")
    val.arrays["labels"][:] = 1
    profiles = fit_controls([first, second])
    assert profiles["v"]["timing_ids"] == []
    extended = extend_timing_support([first, second, val], profiles)
    assert extended["v"]["timing_ids"] == []  # 30 pairs, no bridge between captures.
    audit = audit_timing_support([first, second, val], profiles)
    assert audit[0]["physical_pairs"] == 30
    assert audit[0]["support_status"] == "insufficient_physical_pairs"
    first.arrays["labels"][1] = 1
    with pytest.raises(ValueError, match="nonnormal"):
        extend_timing_support([first], profiles)


def test_early_gate_requires_supported_bytes_and_preserves_late_gap_support():
    gap = Evidence(np.ones(6), np.array([True, True, True, True, True, False]))
    signed = np.array([-1, -1, -1, 1, 0, 1])
    byte = Evidence(
        np.array([10, 10, 0, 0, 0, 10]),
        np.array([True, False, True, False, True, True]),
    )
    gated = corroborate_early_gap(gap, signed, byte, 5)
    np.testing.assert_equal(gated.supported, [True, False, False, True, True, False])
    np.testing.assert_equal(gated.score, gap.score)
    np.testing.assert_equal(
        corroborate_early_gap(gap, signed, byte, None).supported,
        [False, False, False, True, True, False],
    )
    with pytest.raises(ValueError, match="aligned"):
        corroborate_early_gap(gap, signed[:2], byte, 5)


def test_parallel_branches_preserve_legacy_detections_despite_different_scales():
    old = Evidence(
        np.array([0, 65, 30, 70, 0.0]), np.array([True, True, True, False, False])
    )
    missing = Evidence(
        np.array([6000, 0, 9000, 9000, 0.0]),
        np.array([True, False, True, False, False]),
    )
    combined = parallel_gap_evidence(old, missing, 64, 8000)
    np.testing.assert_equal(combined.score, [0, 1, 1, 0, 0])
    np.testing.assert_equal(combined.supported, [True, True, True, False, False])
    np.testing.assert_equal(
        parallel_gap_evidence(old, missing, 64, None).score, [0, 1, 0, 0, 0]
    )
    # Extending the observation sequence cannot change earlier pointwise decisions.
    prefix = parallel_gap_evidence(
        Evidence(old.score[:2], old.supported[:2]),
        Evidence(missing.score[:2], missing.supported[:2]),
        64,
        8000,
    )
    np.testing.assert_equal(prefix.score, combined.score[:2])
