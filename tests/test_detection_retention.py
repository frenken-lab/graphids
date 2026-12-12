"""Frozen-source count floors, cohort checks and report lineage boundaries."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from graphids.artifacts import link
from graphids.detection import Policy
from graphids.detection_diagnostics import retention_report
from graphids.detection_io import write_json
from scripts.event_detection_retention import retention_analysis


def counts(tp, positives, fp, negatives):
    return dict(
        tp=tp,
        fp=fp,
        positives=positives,
        negatives=negatives,
        physical_rows=positives + negatives,
        unknown=0,
    )


def combine(*rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]}


@pytest.fixture
def candidates():
    rows = []
    # Candidate 'hidden' gains family TP but loses one vehicle's detection.
    for name, a, b, dos, fp in (
        ("reference", 40, 40, 1000, 100),
        ("hidden", 39, 42, 1000, 99),
        ("improved", 40, 43, 1000, 99),
        ("family_loss", 40, 39, 1000, 90),
        ("dos_loss", 40, 43, 999, 90),
    ):
        policy = Policy(
            novelty=True,
            specialist=name,
            normal_frames=10000,
            allowed_fp=1,
            achieved_fp=1,
        )
        normal = counts(0, 0, 1, 10000)
        first, second, flood = (
            counts(a, 40, fp - 1, 1000),
            counts(b, 60, 0, 1000),
            counts(dos, 1000, 0, 1000),
        )
        rows.append(
            dict(
                identifier=policy.identifier,
                policy=asdict(policy),
                aggregate=combine(normal, first, second, flood),
                non_dos=combine(first, second),
                dos=flood,
                normal=normal,
                attack_recording_negatives=counts(0, 0, fp - 1, 3000),
                by_family=dict(normal=normal, gear=combine(first, second), dos=flood),
                by_recording=dict(
                    normal=normal, vehicle_a=first, vehicle_b=second, dos=flood
                ),
            )
        )
    return rows


def test_family_floor_can_hide_recording_loss_and_dos_is_retained(candidates):
    before = deepcopy(candidates)
    result = retention_report(candidates[0], candidates)
    ref, hidden, improved, family_loss, dos_loss = [r["identifier"] for r in candidates]
    assert result["family_retaining"] == sorted([ref, hidden, improved])
    assert result["recording_retaining"] == sorted([ref, improved])
    assert result["family_retaining_improvements"] == sorted([hidden, improved])
    assert result["recording_retaining_improvements"] == [improved]
    assert result["recording_retaining_frontier"] == [improved]
    points = {p["identifier"]: p for p in result["points"]}
    assert points[hidden]["family_tp_losses"] == {}
    assert points[hidden]["recording_tp_losses"] == dict(vehicle_a=1)
    assert points[family_loss]["family_tp_losses"] == dict(gear=1)
    assert points[dos_loss]["family_tp_losses"] == dict(dos=1)
    assert candidates == before


@pytest.mark.parametrize(
    "change, message",
    [
        ("groups", "different groups"),
        ("population", "different group populations"),
        ("partition", "do not partition"),
        ("budget", "same feasible budget"),
        ("normal_fp", "normal-frame budget"),
        ("duplicate", "duplicate candidate"),
    ],
)
def test_retention_rejects_incomparable_source_counts(candidates, change, message):
    if change == "groups":
        candidates[1]["by_recording"].pop("vehicle_a")
    elif change == "population":
        candidates[1]["by_recording"]["vehicle_a"]["positives"] += 1
    elif change == "partition":
        candidates[1]["by_family"]["gear"]["tp"] += 1
    elif change == "budget":
        candidates[1]["policy"]["allowed_fp"] += 1
    elif change == "normal_fp":
        candidates[1]["normal"]["fp"] += 1
    else:
        candidates.append(deepcopy(candidates[1]))
    with pytest.raises(ValueError, match=message):
        retention_report(candidates[0], candidates)


def test_hash_bound_source_join_preserves_selection_and_rejects_mismatched_lineage(
    tmp_path, candidates
):
    system_path, source_path, refinement_path = [
        tmp_path / f"{k}.json" for k in ("system", "source", "refinement")
    ]
    write_json(system_path, dict(stage="source_diagnostic"))
    source = dict(
        status="complete",
        system=link(system_path),
        candidates=candidates[:1],
        selected={
            "0.0001": dict(
                identifier=candidates[0]["identifier"], policy=candidates[0]["policy"]
            )
        },
    )
    write_json(source_path, source)
    identity = link(source_path)
    refinement = dict(
        status="complete",
        candidates=candidates,
        protocol=dict(
            source_report=identity,
            parent_system=source["system"],
            post_hoc_source_analysis=True,
            policy_promotion=False,
        ),
    )
    write_json(refinement_path, refinement)
    result = retention_analysis(
        identity, tmp_path / "result", refinement=link(refinement_path)
    )
    assert len(result["comparison"]["points"]) == 5
    assert result["protocol"]["acceptance_constraints_adopted"] is False
    assert identity == link(source_path)
    refinement["protocol"]["source_report"] = identity | dict(sha256="0" * 64)
    write_json(refinement_path, refinement)
    with pytest.raises(ValueError, match="exact source report"):
        retention_analysis(
            identity, tmp_path / "bad-lineage", refinement=link(refinement_path)
        )
    refinement["protocol"]["source_report"] = identity
    refinement["candidates"][0]["aggregate"]["tp"] -= 1
    write_json(refinement_path, refinement)
    with pytest.raises(ValueError, match="repeated candidate differs"):
        retention_analysis(
            identity, tmp_path / "bad-duplicate", refinement=link(refinement_path)
        )
    source_path.write_text("corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        retention_analysis(identity, tmp_path / "bad-hash")
    assert not (tmp_path / "bad-lineage").exists()
    assert not (tmp_path / "bad-duplicate").exists()
    assert not (tmp_path / "bad-hash").exists()


def test_assessment_report_is_rejected_before_publication(tmp_path):
    system = tmp_path / "system.json"
    source = tmp_path / "source.json"
    write_json(system, dict(stage="calibrated"))
    write_json(source, dict(status="complete", system=link(system)))
    with pytest.raises(ValueError, match="source-only"):
        retention_analysis(link(source), tmp_path / "output")
    assert not (tmp_path / "output").exists()
