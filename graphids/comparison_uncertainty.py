"""Paired acquisition bootstrap for the predeclared non-DoS AP contrasts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def acquisition_units(entries):
    """Close overlapping group declarations before treating captures as units."""
    parent = {}

    def find(group):
        parent.setdefault(group, group)
        if parent[group] != group:
            parent[group] = find(parent[group])
        return parent[group]

    for entry in entries:
        groups = entry.acquisition_groups
        if not groups:
            raise ValueError("acquisition groups required")
        for group in groups:
            parent[find(group)] = find(groups[0])
    units, vehicles = {}, {}
    for entry in entries:
        unit = find(entry.acquisition_groups[0])
        vehicle = entry.recording.vehicle
        if unit in vehicles and vehicles[unit] != vehicle:
            raise ValueError("one acquisition unit cannot span vehicle strata")
        units[entry.recording.key] = unit
        vehicles[unit] = vehicle
    return units, vehicles


@dataclass(frozen=True)
class RankedAP:
    """One tied-score ordering, reused with integer acquisition multiplicities."""

    positive: np.ndarray
    unit: np.ndarray
    ends: np.ndarray

    @classmethod
    def prepare(cls, scores, labels, units):
        scores, labels, units = map(np.asarray, (scores, labels, units))
        if (
            scores.ndim != 1
            or scores.shape != labels.shape
            or scores.shape != units.shape
        ):
            raise ValueError(
                "aligned one-dimensional scores, labels and units required"
            )
        if not np.isfinite(scores).all() or not np.isin(labels, (-1, 0, 1)).all():
            raise ValueError("finite scores and known/unknown binary labels required")
        if not np.issubdtype(units.dtype, np.integer) or np.any(units < 0):
            raise ValueError("nonnegative integer unit indices required")
        known = labels >= 0
        scores, labels, units = scores[known], labels[known], units[known]
        if not len(scores):
            raise ValueError("known-label endpoint rows required")
        order = np.argsort(-scores, kind="stable")
        values = scores[order]
        ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(values) - 1]
        return cls(labels[order] == 1, units[order], ends)

    def ap(self, multiplicities):
        weight = np.asarray(multiplicities)[self.unit]
        positive = np.cumsum(weight * self.positive, dtype=np.float64)[self.ends]
        total = np.cumsum(weight, dtype=np.float64)[self.ends]
        if positive[-1] == 0 or total[-1] == positive[-1]:
            return None
        increments = np.diff(np.r_[0.0, positive])
        precision = np.divide(
            positive, total, out=np.zeros_like(positive), where=total > 0
        )
        return float(np.sum(increments * precision) / positive[-1])


def paired_acquisition_ap(
    scores,
    labels,
    row_units,
    vehicle_by_unit,
    *,
    seed,
    resamples,
    minimum_acquisitions=5,
    minimum_valid_fraction=0.95,
):
    """Stratified paired AP differences, retaining related variants in one draw.

    Inputs already exclude DoS recordings. Unknown labels remain outside AP.
    Score ordering is cached, but every draw recomputes the pooled frame AP;
    this is neither a mean of recording APs nor a frame bootstrap.
    """
    methods = ("graph_mamba", "gru", "histogram")
    if set(scores) != set(methods):
        raise ValueError("all three locked methods required")
    if resamples < 1 or minimum_acquisitions < 1 or not 0 < minimum_valid_fraction <= 1:
        raise ValueError("invalid bootstrap support settings")
    labels, row_units = np.asarray(labels), np.asarray(row_units)
    if (
        labels.ndim != 1
        or row_units.shape != labels.shape
        or not np.isin(labels, (-1, 0, 1)).all()
    ):
        raise ValueError("aligned binary/unknown labels and acquisition units required")
    if not np.any(labels >= 0):
        return dict(
            status="insufficient_acquisition_support",
            requirements=["known-label endpoint rows required"],
            acquisitions=0,
            valid_resamples=0,
            contrasts={},
        )
    units = sorted(set(row_units[labels >= 0]))
    if any(u not in vehicle_by_unit for u in units):
        raise ValueError("vehicle stratum required for each acquisition")
    index = {u: i for i, u in enumerate(units)}
    # Unknown rows have zero contribution; avoid requiring a unit for them.
    indices = np.searchsorted(np.asarray(units), row_units)
    ranked = {m: RankedAP.prepare(scores[m], labels, indices) for m in methods}
    observed = {m: ranked[m].ap(np.ones(len(units), dtype=np.int64)) for m in methods}
    strata = {
        v: np.array([index[u] for u in units if vehicle_by_unit[u] == v])
        for v in sorted({vehicle_by_unit[u] for u in units})
    }
    result = dict(
        status="insufficient_acquisition_support",
        seed=seed,
        resamples=resamples,
        acquisitions=len(units),
        strata={v: len(x) for v, x in strata.items()},
        observed_ap=observed,
        valid_resamples=0,
        contrasts={},
        requirements=[],
    )
    if len(units) < minimum_acquisitions:
        result["requirements"].append(
            f"at least {minimum_acquisitions} acquisitions required"
        )
    if any(len(x) < 2 for x in strata.values()):
        result["requirements"].append(
            "at least two acquisition units per vehicle required"
        )
    if any(x is None for x in observed.values()):
        result["requirements"].append("both endpoint classes required")
    if result["requirements"]:
        return result
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        counts = np.zeros(len(units), dtype=np.int64)
        for members in strata.values():
            np.add.at(counts, rng.choice(members, size=len(members), replace=True), 1)
        ap = {m: ranked[m].ap(counts) for m in methods}
        if all(x is not None for x in ap.values()):
            differences.append([ap["graph_mamba"] - ap[m] for m in methods[1:]])
    result["valid_resamples"] = len(differences)
    if len(differences) / resamples < minimum_valid_fraction:
        result["requirements"].append(
            "fewer than 95% of paired resamples have both classes"
        )
        return result
    for column, method in enumerate(methods[1:]):
        interval = np.quantile(np.asarray(differences)[:, column], [0.0125, 0.9875])
        result["contrasts"][method] = dict(
            difference=observed["graph_mamba"] - observed[method],
            interval_97_5_percent=interval.tolist(),
        )
    result.update(
        status="complete",
        superiority_supported=all(
            x["interval_97_5_percent"][0] > 0 for x in result["contrasts"].values()
        ),
    )
    return result


def analyze_assessments(
    root, roster_path, protocol_path, assessment_paths, output, *, corpus_map=None
):
    """Verify locked models, an eligible roster and paired physical-row coverage."""
    from graphids._fs import atomic_write_json, file_hash
    from graphids.artifacts import link, verify_link
    from graphids.comparison_assessment import readiness
    from graphids.data.events import (
        EventRecording,
        materialize_events,
        recording_digest,
    )
    from graphids.data.recordings import iter_rows
    from graphids.exp.comparison import load_study

    locked = json.loads(protocol_path.read_text())
    models = {x["method"]: x for x in locked["models"]}
    methods = {"graph_mamba", "gru", "histogram"}
    if set(assessment_paths) != methods or set(models) != methods:
        raise ValueError("all three locked assessments required")
    if locked["study"] != link(root / "study.json"):
        raise ValueError("locked study identity differs")
    reports = {
        m: json.loads((p / "report.json").read_text())
        for m, p in assessment_paths.items()
    }
    mode, axis = reports["graph_mamba"]["mode"], reports["graph_mamba"]["axis"]
    # This gate precedes evaluation traffic, score arrays and model artifact reads.
    corpus = json.loads(corpus_map.read_text()) if corpus_map else None
    checked, roster = readiness(root, roster_path, mode, axis, corpus)
    if checked["status"] != "ready":
        raise ValueError(json.dumps(checked))
    for artifact in roster.review_evidence:
        verify_link(artifact.model_dump())
    cfg, _, _ = load_study(root)
    if roster.source_manifest_digest != locked["source_manifest_digest"]:
        raise ValueError("locked source population differs")
    entries = [r for r in roster.records if r.role == "evaluation"]
    units, vehicles = acquisition_units(entries)
    events = {}
    for entry in entries:
        rec = entry.recording
        if file_hash(Path(rec.path)) != rec.sha256:
            raise ValueError("evaluation recording changed")
        event = EventRecording(materialize_events(rec, Path(cfg.cache_root)))
        if event.digest != recording_digest(rec) or event.digest != recording_digest(
            event.recording
        ):
            raise ValueError(
                "evaluation cache metadata differs from approved recording"
            )
        count = 0
        for count, row in enumerate(iter_rows(rec), 1):
            label = -1 if row["label"] is None else row["label"]
            if count > event.count or event.arrays["labels"][count - 1] != label:
                raise ValueError("evaluation cache labels differ from recording")
        if count != event.count:
            raise ValueError("evaluation label coverage differs from recording")
        events[rec.key] = event
    included = [r.recording.key for r in entries if r.family != "dos"]
    scores = {}
    execution_limits = json.loads(
        (assessment_paths["graph_mamba"] / "protocol.json").read_text()
    ).get("graph_execution_limits")
    for method, report in reports.items():
        for artifact in ("report", "model", "timing"):
            verify_link(models[method][artifact])
        bound = json.loads((assessment_paths[method] / "protocol.json").read_text())
        limits = bound.get("graph_execution_limits")
        if limits is not None:
            from graphids.comparison_assessment import GraphExecutionLimits

            GraphExecutionLimits.model_validate_json(verify_link(limits).read_text())
            if limits not in [x.model_dump() for x in roster.review_evidence]:
                raise ValueError("execution limits absent from reviewed evidence")
        if limits != execution_limits:
            raise ValueError("assessment execution declarations differ")
        if (
            report["status"] != "complete"
            or report["mode"] != mode
            or report["axis"] != axis
            or report["roster"] != link(roster_path)
            or bound["roster"] != link(roster_path)
            or bound["mode"] != mode
            or bound["axis"] != axis
            or report["model"] != models[method]["model"]
            or bound["model"] != models[method]["model"]
            or bound["timing"] != models[method]["timing"]
            or bound["source_threshold"] != models[method]["source_threshold"]
            or bound["corpus_by_dataset"] != (corpus or cfg.corpus_by_dataset)
        ):
            raise ValueError("assessment does not match locked models/roster/condition")
        verify_link(report["thresholds"])
        coverage = report["coverage"]
        if len(coverage) != len(events) or {x["recording"] for x in coverage} != set(
            events
        ):
            raise ValueError("exact paired evaluation coverage required")
        values = {}
        for row in coverage:
            key = row["recording"]
            event = events[key]
            if (
                row["row_start"] != 0
                or row["count"] != event.count
                or row["digest"] != event.digest
            ):
                raise ValueError("evaluation row identity differs")
            value = np.load(verify_link(row["artifact"]), allow_pickle=False)
            if value.shape != (event.count,) or not np.isfinite(value).all():
                raise ValueError("finite physical-row scores required")
            values[key] = value
        scores[method] = np.concatenate([values[k] for k in included])
    labels = np.concatenate([events[k].arrays["labels"] for k in included])
    unit_index = {u: i for i, u in enumerate(sorted({units[k] for k in included}))}
    row_units = np.concatenate(
        [
            np.full(events[k].count, unit_index[units[k]], dtype=np.int32)
            for k in included
        ]
    )
    settings = locked["uncertainty"]
    result = paired_acquisition_ap(
        scores,
        labels,
        row_units,
        {i: vehicles[u] for u, i in unit_index.items()},
        seed=settings["bootstrap_seed"],
        resamples=settings["resamples"],
        minimum_acquisitions=settings["minimum_acquisitions_for_ci"],
    )
    result.update(
        protocol=link(protocol_path),
        roster=link(roster_path),
        mode=mode,
        axis=axis,
        assessment_reports={
            m: link(p / "report.json") for m, p in assessment_paths.items()
        },
        graph_execution_limits=execution_limits,
        acquisition_units=units,
        interpretation="Paired acquisition uncertainty; source selection is not independent confirmation.",
    )
    if corpus_map:
        result["corpus_map"] = link(corpus_map)
    if output.exists():
        raise FileExistsError(output)
    atomic_write_json(output, result)
    return result
