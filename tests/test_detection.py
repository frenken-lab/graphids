"""Independent oracles for joint budgets, selection, and changed decisions."""

from dataclasses import replace

import numpy as np
import pytest

from graphids.detection.policy import (
    Evidence,
    Policy,
    apply_policy,
    comparison,
    fit_policy,
    study,
)


def population():
    # 10,000 normal frames allow one FP at the primary budget.
    n = 10006
    normal = np.arange(n) < 10000
    labels = np.zeros(n, int)
    labels[10000:10003] = 1
    labels[-1] = -1
    classifier = np.zeros(n)
    classifier[10000] = 0.8
    classifier[10002] = 0.9
    specialist = np.zeros(n)
    specialist[10001] = 1.0
    evidence = dict(
        classifier=Evidence(classifier, np.ones(n, bool)),
        novelty=Evidence(np.zeros(n), np.ones(n, bool)),
        specialist=Evidence(specialist, np.ones(n, bool)),
    )
    families = np.full(n, "normal", dtype=object)
    families[10000:] = "spoofing"
    families[10002] = "dos"
    return evidence, labels, families, normal


def test_total_budget_ties_novelty_reservation_and_unsupported_exposure():
    evidence, _, _, normal = population()
    evidence["classifier"].score[:3] = 0.7  # Cannot split this normal tie.
    evidence["novelty"].score[4] = 1
    evidence["specialist"].supported[5:10000] = False
    for fraction in (0, 0.1, 0.25, 0.5, 0.75, 1):
        p = fit_policy(
            evidence, normal, novelty=True, specialist="specialist", fraction=fraction
        )
        predicted, reasons = apply_policy(evidence, p)
        assert p.allowed_fp == p.achieved_fp == 1
        assert sum(bool(predicted[i]) for i in range(10000)) == 1
        assert not reasons["classifier"][:3].any()
        assert not reasons["specialist"][5:10000].any()
    assert not fit_policy(evidence, normal, novelty=True, rate=0).feasible
    evidence["specialist"].supported[:] = False
    assert not fit_policy(
        evidence, normal, novelty=True, specialist="specialist"
    ).feasible


def test_selection_gate_and_gained_lost_counts_use_changed_baseline():
    evidence, labels, families, normal = population()
    result = study(
        evidence,
        labels,
        families,
        np.full(len(labels), "v"),
        np.full(len(labels), "capture"),
        normal,
        rates=(1e-4,),
    )
    selected = Policy(**result["selected"]["0.0001"]["policy"])
    assert selected.specialist == "specialist"
    rows = result["candidates"]
    winner = next(r for r in rows if r["identifier"] == selected.identifier)
    assert winner["eligible_for_independent_confirmation"]
    assert winner["non_dos"]["gained_tp"] == 1
    assert winner["aggregate"]["unknown"] == 1
    assert winner["dos"]["lost_tp"] == 0
    assert comparison(
        np.array([1, 0, 1, 0], bool),
        np.array([0, 1, 0, 1], bool),
        np.array([1, 1, 0, 0]),
    ) == dict(gained_tp=1, lost_tp=1, gained_fp=1, lost_fp=1)
    # Equal evidence earns no extra component, deterministically.
    evidence["specialist"].score[:] = 0
    winner = study(
        evidence,
        labels,
        families,
        np.full(len(labels), "v"),
        np.full(len(labels), "capture"),
        normal,
        rates=(1e-4,),
    )["selected"]["0.0001"]
    assert winner["policy"]["specialist"] is None
    assert not winner["policy"]["novelty"]


def test_nonzero_integer_allocations_match_independent_trigger_counts():
    evidence, _, _, normal = population()
    evidence["classifier"].score[:10000] = np.linspace(0, 1, 10000)
    evidence["specialist"].score[:10000] = np.linspace(1, 0, 10000)
    evidence["novelty"].score[5000] = 1
    for fraction, classifier_fp, specialist_fp in (
        (0, 9, 0),
        (0.1, 9, 0),
        (0.25, 7, 2),
        (0.5, 5, 4),
        (0.75, 3, 6),
        (1, 0, 9),
    ):
        policy = fit_policy(
            evidence,
            normal,
            novelty=True,
            specialist="specialist",
            fraction=fraction,
            rate=1e-3,
        )
        predicted, reasons = apply_policy(evidence, policy)
        assert int((normal & reasons["classifier"]).sum()) == classifier_fp
        assert int((normal & reasons["specialist"]).sum()) == specialist_fp
        assert int((normal & predicted).sum()) == policy.allowed_fp == 10


def test_dos_floor_excludes_a_nondos_improvement_that_loses_dos():
    evidence, labels, families, normal = population()
    evidence["classifier"].score[0] = 0.95
    # The zero-allocation classifier threshold loses DoS, but the standalone
    # classifier can spend its one normal FP and detect it.
    evidence["specialist"].score[1] = 0.9
    evidence["specialist"].score[10001] = 0.91
    result = study(
        evidence,
        labels,
        families,
        np.full(len(labels), "v"),
        np.full(len(labels), "capture"),
        normal,
        rates=(1e-4,),
    )
    assert any(
        not r["eligible"] and r["policy"]["feasible"] for r in result["candidates"]
    )
    chosen = Policy(**result["selected"]["0.0001"]["policy"])
    predicted, _ = apply_policy(evidence, chosen)
    assert predicted[10002]


def test_support_validation_and_label_free_policy_application():
    evidence, labels, _, normal = population()
    policy = fit_policy(evidence, normal)
    before, _ = apply_policy(evidence, policy)
    labels[:] = -1
    np.testing.assert_array_equal(before, apply_policy(evidence, policy)[0])
    with pytest.raises(ValueError, match="infeasible"):
        apply_policy(evidence, replace(policy, feasible=False))
    with pytest.raises(ValueError, match="finite"):
        Evidence(np.array([np.nan]), np.ones(1, bool))
    Evidence(np.array([np.nan]), np.zeros(1, bool))
    with pytest.raises(ValueError, match="normal exposure"):
        fit_policy(evidence, np.zeros(len(normal), bool))
    with pytest.raises(ValueError, match="allocation"):
        Policy(fraction=0.25)
