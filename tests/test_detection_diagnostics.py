"""Independent tradeoff, timing-direction and retrospective proximity oracles."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from graphids.detection import Evidence, Policy, apply_policy
from graphids.detection_diagnostics import (
    TradeoffConstraints,
    attribute_recording,
    nearest_attack_distance,
    pareto_frontier,
    tradeoff_report,
)


def counts(tp, positives, fp, negatives):
    return dict(
        tp=tp,
        fp=fp,
        positives=positives,
        negatives=negatives,
        physical_rows=positives + negatives,
        recall=tp / positives if positives else None,
    )


def frozen_report():
    rows = []
    for specialist, fraction, tp, dos, fp in (
        (None, 0, 80, 1000, 100),
        ("gap", 0, 90, 1000, 101),
        ("gap", 0.25, 91, 1000, 150),
        ("gap", 0.1, 92, 999, 95),
        ("byte_transition", 0, 80, 1000, 80),
    ):
        p = Policy(
            novelty=True,
            specialist=specialist,
            fraction=fraction,
            normal_frames=10000,
            allowed_fp=1,
            achieved_fp=1,
        )
        rows.append(
            dict(
                identifier=p.identifier,
                policy=asdict(p),
                non_dos=counts(tp, 100, fp - 1, 10000),
                dos=counts(dos, 1000, 0, 1000),
                aggregate=counts(tp + dos, 1100, fp, 11000),
                normal=counts(0, 0, 1, 10000),
                attack_recording_negatives=counts(0, 0, fp - 1, 1000),
            )
        )
    return dict(
        candidates=rows,
        selected={
            "0.0001": dict(identifier=rows[2]["identifier"], policy=rows[2]["policy"])
        },
    )


def test_frontier_retains_ties_and_is_independent_of_input_order():
    points = [
        dict(identifier=k, non_dos_tp=tp, all_negative_fp=fp)
        for k, tp, fp in (
            ("a", 4, 2),
            ("b", 4, 2),
            ("c", 5, 3),
            ("d", 3, 2),
            ("e", 4, 4),
        )
    ]
    assert pareto_frontier(points) == ["a", "b", "c"]
    assert pareto_frontier(points[::-1]) == ["a", "b", "c"]
    assert pareto_frontier([]) == []


def test_constraints_are_explicit_and_original_selection_is_preserved():
    report = frozen_report()
    before = deepcopy(report)
    result = tradeoff_report(report)
    assert result["recommendation"] is None
    assert "classifier+novelty=1+gap@0.25" not in result["unconstrained_frontier"]
    assert "classifier+novelty=1+gap@0.25" in result["no_dos_loss_frontier"]
    conservative = tradeoff_report(
        report, constraints=TradeoffConstraints(max_fp_increase=0.02)
    )
    assert conservative["recommendation"]["identifier"] == "classifier+novelty=1+gap@0"
    strict = tradeoff_report(report, constraints=TradeoffConstraints(max_fp_increase=0))
    assert strict["recommendation"]["identifier"] == "classifier+novelty=1+none@0"
    relaxed = tradeoff_report(
        report, constraints=TradeoffConstraints(max_fp_increase=0, max_dos_tp_loss=1)
    )
    assert relaxed["recommendation"]["identifier"] == "classifier+novelty=1+gap@0.1"
    assert report == before


def test_frontier_rejects_mixed_cohorts_and_bad_constraints():
    report = frozen_report()
    report["candidates"][1]["non_dos"]["positives"] -= 1
    with pytest.raises(ValueError, match="different populations"):
        tradeoff_report(report)
    with pytest.raises(ValueError):
        TradeoffConstraints(max_fp_increase=float("nan"))
    with pytest.raises(ValueError):
        TradeoffConstraints(max_fp_increase=0, max_dos_tp_loss=-1)


def test_label_distance_matches_pairwise_oracle_with_ties_and_unknowns():
    times = np.array([0, 1, 1, 2, 10, 11, 12.0])
    labels = np.array([0, 0, 1, 0, 0, 1, -1])
    expected = np.abs(times[:, None] - np.array([1, 11])[None]).min(1)
    np.testing.assert_equal(nearest_attack_distance(times, labels), expected)
    assert np.isinf(nearest_attack_distance(times, np.zeros(7))).all()
    with pytest.raises(ValueError, match="ordered"):
        nearest_attack_distance(times[::-1], labels)


def test_error_attribution_counts_sign_support_and_changed_decisions():
    times = np.array([0, 1, 1, 2, 10, 11, 12.0])
    labels = np.array([0, 0, 1, 0, 0, 1, -1])
    events = SimpleNamespace(
        count=7,
        digest="source",
        recording=SimpleNamespace(key="capture", vehicle="v"),
        arrays=dict(times=times, ids=np.array([10] * 6 + [99]), labels=labels),
        previous_rows=np.array([-1, 0, 1, 2, 3, 4, -1]),
    )
    evidence = dict(
        classifier=Evidence(
            np.array([0.1, 0.9, 0.2, 0.1, 0.1, 0.9, 0.9]), np.ones(7, bool)
        ),
        novelty=Evidence(np.array([0, 0, 0, 0, 0, 0, 1.0]), np.ones(7, bool)),
        gap=Evidence(
            np.array([0, 0, 0.7, 0, 1.5, 0, 0]),
            np.array([False, True, True, True, True, True, False]),
        ),
        byte_transition=Evidence(
            np.zeros(7), np.array([True, True, True, True, False, False, False])
        ),
    )
    profiles = dict(
        v=dict(
            timing_ids=[10],
            timing_statistics=[[1, 0, 1, 99], [1, 0, 1, 99], [1, np.log(2), 1, 99]],
        )
    )
    baseline = Policy(novelty=True, classifier_threshold=0.5)
    candidate = Policy(
        novelty=True,
        specialist="gap",
        fraction=0.25,
        classifier_threshold=0.95,
        specialist_threshold=0.5,
    )
    unchanged = deepcopy(profiles)
    result = attribute_recording(events, evidence, baseline, candidate, profiles)
    summary = result["summary"]
    assert {
        name: summary[name]
        for name in ("new_fp", "removed_fp", "gained_tp", "lost_tp", "remaining_miss")
    } == dict(new_fp=1, removed_fp=1, gained_tp=1, lost_tp=1, remaining_miss=1)
    assert summary["byte_unsupported_misses"] == 1
    assert summary["gap_unsupported_misses"] == 0
    assert sum(g["physical_rows"] for g in result["groups"]) == 7
    assert sum(g["unknown"] for g in result["groups"]) == 1
    examples = {e["category"]: e for e in result["examples"]}
    assert examples["new_fp"]["row"] == 4
    assert examples["new_fp"]["direction"] == "late"
    assert examples["gained_tp"]["direction"] == "early"
    assert (
        examples["removed_fp"]["nearest_labeled_attack_seconds"] == 0
    )  # Same clock, still a negative frame.
    assert examples["removed_fp"]["label"] == 0
    assert profiles == unchanged
    original, _ = apply_policy(evidence, candidate)
    labels[5] = 0
    np.testing.assert_equal(apply_policy(evidence, candidate)[0], original)
