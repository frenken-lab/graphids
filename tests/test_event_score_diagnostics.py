"""Matched-support timing interventions and exact payload-tail attribution."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from graphids.data.context import fit_timing_statistics, previous_rows
from scripts.event_causal_controls import evaluate
from scripts.event_failure_report import budget_point
from scripts.event_payload_control import fit_payload_profiles, payload_scores
from scripts.event_score_diagnostics import (
    TIMING_ARMS,
    audit_timing_fit,
    diagnose,
    id_score_scales,
    markdown,
    tail_attribution,
    timing_scores,
)
from tests.test_event_failure_report import events, report_fixture


def test_timing_clipping_intervention_matches_serial_oracle_and_saturates():
    query = events("q", [10, 11, 10, 10, 11, 10], [0] * 6, role="val_query")
    query.arrays["times"] = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 100.0])
    keys = np.array([10])
    tables = np.array([[1.0, 0, 1, 3], [2, 0.1, 2, 4], [1, 0.2, 0.3, 2]])
    before = tables.copy()
    result = timing_scores(query, keys, tables)
    latest = {}
    for row, (can_id, time) in enumerate(
        zip(query.arrays["ids"], query.arrays["times"], strict=True)
    ):
        seen = can_id in latest
        supported = seen and can_id == 10
        assert result["supported"][row] == supported
        gap = time - latest[can_id] if seen else 0
        scale, center, spread, clip = tables[2 if supported else 1]
        assert result["clipped"][row] == pytest.approx(
            (np.log1p(min(gap, clip) / scale) - center) / spread if seen else 0
        )
        assert result["unclipped"][row] == pytest.approx(
            (np.log1p(gap / scale) - center) / spread if seen else 0
        )
        latest[can_id] = time
    assert result["clip_applied"].tolist() == [False, False, False, False, False, True]
    assert result["unclipped"][-1] > result["clipped"][-1]
    np.testing.assert_array_equal(tables, before)
    # Unknown timing IDs may have fallback feature values but never native support.
    assert not result["supported"][[1, 4]].any()
    assert not timing_scores(query, [], tables[:2])["supported"].any()


def test_vehicle_pooling_changes_tables_without_changing_common_prediction_rows():
    local_a = events("a", [10] * 6, [0] * 6, normal=True)
    local_b = events("b", [10] * 6, [0] * 6, normal=True, vehicle="b")
    local_b.arrays["times"] *= 10
    a_ids, a_table = fit_timing_statistics([local_a], min_support=2)
    pooled_ids, pooled_table = fit_timing_statistics([local_a, local_b], min_support=2)
    query = events("q", [10] * 4, [0] * 4, role="val_query")
    query.arrays["times"] = np.array([0.0, 0.5, 5.0, 100.0])
    a = timing_scores(query, a_ids, a_table)
    pooled = timing_scores(query, pooled_ids, pooled_table)
    np.testing.assert_array_equal(a["supported"], pooled["supported"])
    assert not np.allclose(a["clipped"][1:], pooled["clipped"][1:])
    # A future timestamp/ID mutation cannot alter preceding scores or support.
    altered = deepcopy(query)
    altered.arrays["times"][-1] += 100
    altered.arrays["ids"][-1] = 99
    altered.previous_rows = previous_rows(altered.arrays["ids"])
    for name, values in a.items():
        np.testing.assert_array_equal(
            timing_scores(altered, a_ids, a_table)[name][:-1], values[:-1]
        )


def tail_fixture():
    train = events("train", [10] * 4 + [11] * 10, [0] * 14, normal=True)
    query = events(
        "normal", [11, 10, 10, 10, 10], [2, 2, 2, 2, 0], normal=True, role="val_query"
    )
    profiles = fit_payload_profiles([train])
    controls = {"normal": payload_scores(query, profiles)}
    return train, query, profiles, controls


@pytest.mark.parametrize("detector", ["byte_marginal", "byte_transition"])
def test_boundary_tie_attribution_recomputes_bytes_and_explains_unused_budget(detector):
    train, query, profiles, controls = tail_fixture()
    values = controls["normal"]
    point = budget_point(values[detector], values["byte_supported"], 0.2)
    report = tail_attribution(dict(normal=query), controls, profiles, detector, point)
    assert report["achieved_fp"] == 1
    assert report["excluded_tie_rows"] == 3
    assert report["fp_if_entire_tie_included"] == 4
    assert report["by_id"][0]["can_id"] == "A"
    assert report["by_id"][0]["unseen_current_value_frames"] == 3
    assert report["by_id"][0]["fully_unseen_current_payload_frames"] == 3
    first = report["by_id"][0]["examples"][0]
    assert first["bytes"][0]["marginal_value_count"] == 0
    assert first["bytes"][0]["position_training_count"] == 4
    assert first["recomputed_score"] == values[detector][first["row"]]
    scales = id_score_scales([train], dict(normal=query), controls, profiles)
    by_id = {e["can_id"]: e for e in scales}
    assert by_id["A"]["training"]["rows"] == 4
    assert by_id["A"]["validation"]["rows"] == 4
    assert (
        by_id["A"]["validation"]["scores"][detector]["max"]
        > by_id["A"]["training"]["scores"][detector]["max"]
    )


def test_diagnosis_preserves_unsupported_unknown_and_identical_metric_populations(
    tmp_path,
):
    dm = report_fixture(tmp_path)
    previous_dir = tmp_path / "previous"
    previous_dir.mkdir()
    previous = evaluate(
        dm, tmp_path, min_support=2, payload_transition=True, output=previous_dir
    )
    pooled_ids, pooled = fit_timing_statistics(
        dm.event_recordings.values(), min_support=2
    )
    output = tmp_path / "diagnosis"
    output.mkdir()
    report = diagnose(
        dm, tmp_path, previous, previous_dir, pooled_ids, pooled, output=output
    )
    assert report["coverage"] == dict(normal=4, weak=6)
    assert report["pooled_timing_fit_matches_checkpoint"]
    assert report["local_gap_reproduction"]
    assert len(report["payload_id_scales"]) == 2
    entry = report["timing_by_recording"]["weak"]
    assert entry["unknown"] == 1
    for detector in entry["detectors"].values():
        assert detector["supported_metrics"]["frames"] == 3
        assert detector["supported_metrics"]["positives"] == 3
        assert detector["at_normal_budgets"][0]["positives"] == 4
        assert detector["at_normal_budgets"][0]["unsupported_positives"] == 1
    assert entry["native_support"]["local"]["unknown"] == 1
    for name, artifact in report["timing_artifacts"].items():
        with np.load(output / artifact["file"]) as arrays:
            assert len(arrays["common_supported"]) == dm.event_recordings[name].count
            for detector in TIMING_ARMS:
                assert not arrays[detector][~arrays["common_supported"]].any()
    json.dumps(report, allow_nan=False)
    assert "Blocking normal payload-score ties" in markdown(report)


def test_diagnosis_rejects_changed_checkpoint_or_control_scores_and_target_arrays(
    tmp_path,
):
    dm = report_fixture(tmp_path)
    previous_dir = tmp_path / "previous"
    previous_dir.mkdir()
    previous = evaluate(
        dm, tmp_path, min_support=2, payload_transition=True, output=previous_dir
    )
    ids, stats = fit_timing_statistics(dm.event_recordings.values(), min_support=2)
    changed = stats.copy()
    changed[-1, 0] *= 2
    with pytest.raises(ValueError, match="checkpoint timing"):
        diagnose(dm, tmp_path, previous, previous_dir, ids, changed)
    dm.event_recordings["reserved"] = SimpleNamespace(
        recording=SimpleNamespace(role="target_reference")
    )
    with pytest.raises(ValueError, match="source query"):
        diagnose(dm, tmp_path, previous, previous_dir, ids, stats)
    del dm.event_recordings["reserved"]
    path = previous_dir / previous["control_artifacts"]["normal"]["file"]
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["gap"][2] += 1
    np.savez_compressed(path, **arrays)
    with pytest.raises(AssertionError):
        diagnose(dm, tmp_path, previous, previous_dir, ids, stats)


def test_timing_rejects_invalid_scales_and_decreasing_clocks():
    query = events("q", [10, 10], [0, 0], role="val_query")
    tables = np.array([[1.0, 0.0, 1.0, 1.0]] * 3)
    tables[2, 2] = 0
    with pytest.raises(ValueError, match="timing tables"):
        timing_scores(query, [10], tables)
    tables[2, 2] = 1
    query.arrays["times"][1] = -1
    with pytest.raises(ValueError, match="timing gaps"):
        timing_scores(query, [10], tables)


def test_fit_audit_allows_bounded_unused_roundoff_but_keeps_scored_tables_exact():
    ids = np.array([10])
    saved = np.array([[1.0, 0.0, 1.0, 1.0], [2.0, 0.1, 0.3, 4.0], [1.0, 0.2, 0.3, 2.0]])
    fitted = saved.copy()
    fitted[1, 2] = np.nextafter(fitted[1, 2], np.inf)
    audit = audit_timing_fit(ids, fitted, ids, saved)
    assert audit["scored_id_tables_exact"] and not audit["all_statistics_exact"]
    assert audit["unscored_max_ulps"] == 1
    fitted[2, 2] = np.nextafter(fitted[2, 2], np.inf)
    with pytest.raises(ValueError, match="checkpoint timing"):
        audit_timing_fit(ids, fitted, ids, saved)
    fitted = saved.copy()
    fitted[1, 2] += 100 * np.spacing(fitted[1, 2])
    with pytest.raises(ValueError, match="checkpoint timing"):
        audit_timing_fit(ids, fitted, ids, saved)
