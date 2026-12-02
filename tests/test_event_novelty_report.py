"""Fixed novelty decisions and total false-positive budgets, independently checked."""

from types import SimpleNamespace

import numpy as np
import pytest

from graphids.data.context import fit_normal_id_profiles, id_novelty
from graphids.evaluation import EventScores
from scripts.event_novelty_report import (
    evaluate_scores,
    fit_budget_points,
    group_report,
)
from scripts.event_repeat_report import read_predictions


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


def test_union_reserves_novelty_false_positives_and_handles_ties_and_unknowns():
    # First four rows are normal selection; a tied classifier pair cannot spend
    # a one-frame allowance. Row 4 is positive; row 5 is unknown and never counted.
    scores = np.array([0.1, 0.8, 0.8, 0.9, 0.2, 0.99])
    novel = np.array([True, False, False, False, True, True])
    labels = np.array([0, 0, 0, 0, 1, -1])
    normal = np.array([True] * 4 + [False] * 2)
    points = fit_budget_points(scores, novel, labels, normal, rates=(0, 0.25, 0.5))
    report = group_report(scores, novel, np.ones(6, bool), labels, points)
    assert not points[0]["combined_feasible"]
    assert report["budgets"][0]["combined_at_budget"] is None
    for point, row in zip(points[1:], report["budgets"][1:], strict=True):
        threshold = point["combined_classifier_threshold"]
        expected = [
            bool(n or s >= threshold) for n, s in zip(novel, scores, strict=True)
        ]
        assert (
            row["combined_at_budget"]["fp"] == sum(expected[:4]) <= point["allowed_fp"]
        )
        assert row["combined_at_budget"]["tp"] == 1
        assert row["incremental_tp"] == 1 and row["incremental_fp"] == 1
        assert row["combined_at_budget"]["unknown"] == 1
    assert report["budgets"][1]["classifier"]["fp"] == 1
    assert report["budgets"][1]["unadjusted_or"]["fp"] == 2


def test_group_reports_keep_coverage_support_and_non_dos_exclusion():
    records, scores = {}, {}
    for key, family, vehicle, normal in (
        ("normal", "normal", "v", True),
        ("attack", "double_spoofing", "v", False),
        ("fuzz", "random_id_fuzzing", "new", False),
        ("dos", "dos", "v", False),
    ):
        records[key] = dict(
            recording=SimpleNamespace(
                role="val_query", verified_normal=normal, vehicle=vehicle
            ),
            family=family,
            arrays=dict(ids=np.array([1, 2])),
        )
        scores[key] = np.array(
            [[0, 0.1, np.nan, 0], [0 if normal else 1, 0.9, np.nan, 0]]
        )
    result = evaluate_scores(records, scores, {"v": dict(ids=[1])})
    assert result["physical_rows"] == 8
    assert result["aggregate"]["novelty"]["physical_rows"] == 8
    assert result["non_dos"]["novelty"]["physical_rows"] == 6
    assert result["by_recording"]["fuzz"]["novelty"]["unsupported_positives"] == 1
    assert result["by_recording"]["fuzz"]["novelty"]["tp"] == 0
    with pytest.raises(ValueError, match="coverage"):
        evaluate_scores(
            records,
            {k: v for k, v in scores.items() if k != "fuzz"},
            {"v": dict(ids=[1])},
        )


def test_prediction_reader_rejects_missing_and_duplicate_rows(tmp_path):
    values = np.array([[0, 1, 0, 0.1, np.nan, 0], [1, 1, 1, 0.9, np.nan, 0]])
    records = dict(
        a=dict(
            recording=SimpleNamespace(role="val_query", payload_length_verified=True),
            digest="digest",
            arrays=dict(
                times=values[:, 0],
                ids=values[:, 1],
                labels=values[:, 2],
                lengths=np.ones(2),
            ),
        )
    )
    writer = EventScores(tmp_path, heads=("classification",))
    writer.write(values[:1], recording="a", source_digest="digest", row_start=0)
    writer.finish({"a": 1})
    with pytest.raises(ValueError, match="coverage"):
        read_predictions(tmp_path, records)
    with pytest.raises(ValueError, match="duplicate/missing"):
        writer = EventScores(tmp_path / "duplicate", heads=("classification",))
        writer.write(values[:1], recording="a", source_digest="digest", row_start=0)
        writer.write(values[:1], recording="a", source_digest="digest", row_start=0)
