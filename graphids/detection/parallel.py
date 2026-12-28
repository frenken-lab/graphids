"""Frozen parallel-gap contracts and causal, recording-bound streaming evidence."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids.artifacts import Artifact, verify_link
from graphids.data.context import id_novelty, previous_rows
from graphids.detection.policy import (
    Evidence,
    Policy,
    apply_policy,
    classifier_threshold,
    fit_policy,
    parallel_gap_evidence,
)
from graphids.detection.profiles import normalize_gaps

CANID = Annotated[int, Field(ge=0, lt=2**29, strict=True)]
Threshold = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ParallelGapSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    extended_profiles: Artifact
    added_ids: dict[str, tuple[CANID, ...]]
    legacy_threshold: Threshold | None
    missing_threshold: Threshold | None


def load_parallel(system, legacy):
    """Validate the nested artifact and exact extension of frozen legacy tables."""
    spec = ParallelGapSpec.model_validate(system["parallel_gap"])
    extended = json.loads(verify_link(spec.extended_profiles.model_dump()).read_text())
    if set(extended) != set(legacy) or set(spec.added_ids) != set(legacy):
        raise ValueError("parallel profile vehicle sets differ")
    for vehicle, old in legacy.items():
        new = extended[vehicle]
        for profile in (old, new):
            keys = np.asarray(profile["timing_ids"], dtype=np.int64)
            stats = np.asarray(profile["timing_statistics"], dtype=np.float64)
            if (
                keys.ndim != 1
                or (np.diff(keys) <= 0).any()
                or ((keys < 0) | (keys >= 2**29)).any()
                or stats.shape != (len(keys) + 2, 4)
                or not np.isfinite(stats).all()
                or (stats[:, (0, 2)] <= 0).any()
                or (stats[:, 3] < 0).any()
            ):
                raise ValueError("invalid frozen timing table")
        old_ids, new_ids = set(old["timing_ids"]), set(new["timing_ids"])
        added = spec.added_ids[vehicle]
        if (
            tuple(sorted(set(added))) != added
            or not old_ids <= new_ids
            or set(added) != new_ids - old_ids
            or old["ids"] != new["ids"]
            or not new_ids <= set(old["ids"])
            or old["recordings"] != new["recordings"]
            or old["rows"] != new["rows"]
        ):
            raise ValueError(
                "parallel added-ID mask or normal-training identity differs"
            )
        positions = np.searchsorted(new["timing_ids"], old["timing_ids"])
        new_stats, old_stats = (
            np.asarray(new["timing_statistics"]),
            np.asarray(old["timing_statistics"]),
        )
        if not np.array_equal(new_stats[:2], old_stats[:2]) or not np.array_equal(
            new_stats[positions + 2], old_stats[2:]
        ):
            raise ValueError("parallel extension changed legacy fitted statistics")
    return spec, extended


class ParallelGapStream:
    """One recording's observed history; profiles never adapt and labels are absent."""

    def __init__(self, legacy, extended, spec: ParallelGapSpec):
        self.legacy, self.extended, self.spec = legacy, extended, spec
        self.identity = None
        self.next_row = 0
        self.last_timestamp = -np.inf
        self.last_times = {}

    def score(self, ids, times, *, recording, source_digest, vehicle, row_start):
        ids, times = np.asarray(ids), np.asarray(times)
        identity = (recording, source_digest, vehicle)
        if (
            row_start != self.next_row
            or (self.identity is not None and identity != self.identity)
            or not recording
            or not source_digest
        ):
            raise ValueError("parallel stream identity or row continuity differs")
        if (
            ids.ndim != 1
            or not len(ids)
            or times.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.integer)
            or ((ids < 0) | (ids >= 2**29)).any()
            or not np.isfinite(times).all()
            or (np.diff(times) < 0).any()
            or times[0] < self.last_timestamp
        ):
            raise ValueError("parallel stream requires valid ordered physical frames")
        previous = previous_rows(ids)
        seen = previous >= 0
        gaps = np.where(seen, times - times[previous.clip(0)], 0)
        keys, first = np.unique(ids, return_index=True)
        for key, row in zip(keys, first, strict=True):
            if int(key) in self.last_times:
                seen[row] = True
                gaps[row] = times[row] - self.last_times[int(key)]
        scores = []
        tracked = set()
        for profiles in (self.legacy, self.extended):
            profile = profiles.get(vehicle)
            if profile is None:
                scores.append(Evidence(np.zeros(len(ids)), np.zeros(len(ids), bool)))
                continue
            timing_ids = np.asarray(profile["timing_ids"], dtype=np.int64)
            tracked.update(map(int, timing_ids))
            values = normalize_gaps(
                ids, gaps, seen, timing_ids, np.asarray(profile["timing_statistics"])
            )
            support = values["timing_supported"]
            scores.append(
                Evidence(
                    np.where(support, np.abs(values["normalized_gap"]), 0), support
                )
            )
        legacy, extended = scores
        missing = Evidence(
            extended.score,
            extended.supported & np.isin(ids, self.spec.added_ids.get(vehicle, ())),
        )
        parallel = parallel_gap_evidence(
            legacy, missing, self.spec.legacy_threshold, self.spec.missing_threshold
        )
        novel, support = id_novelty(ids, vehicle, self.legacy)
        # Retain history only for profiled IDs, bounding state even on random-ID traffic.
        _, reverse_first = np.unique(ids[::-1], return_index=True)
        for key, offset in zip(keys, reverse_first, strict=True):
            if int(key) in tracked:
                self.last_times[int(key)] = float(times[len(ids) - 1 - offset])
        self.identity, self.next_row, self.last_timestamp = (
            identity,
            row_start + len(ids),
            float(times[-1]),
        )
        return dict(
            gap=legacy,
            gap_missing=missing,
            gap_parallel=parallel,
            novelty=Evidence(novel.astype(float), support),
        )


def score_parallel(events, legacy, extended, spec, directory, *, chunk_events=16384):
    """Score exact physical rows with a fresh stream per recording and disk outputs."""
    if chunk_events < 1:
        raise ValueError("chunk size must be positive")
    result = {
        name: Evidence(
            np.lib.format.open_memmap(
                directory / f"{name}.npy",
                mode="w+",
                dtype="float64",
                shape=(events.count,),
            ),
            np.zeros(events.count, bool),
        )
        for name in ("gap", "gap_missing", "gap_parallel", "novelty")
    }
    state = ParallelGapStream(legacy, extended, spec)
    for start in range(0, events.count, chunk_events):
        stop = min(events.count, start + chunk_events)
        values = state.score(
            events.arrays["ids"][start:stop],
            events.arrays["times"][start:stop],
            recording=events.recording.key,
            source_digest=events.digest,
            vehicle=events.recording.vehicle,
            row_start=start,
        )
        for name, component in values.items():
            result[name].score[start:stop] = component.score
            result[name].supported[start:stop] = component.supported
    if state.next_row != events.count:
        raise ValueError("incomplete parallel stream coverage")
    for component in result.values():
        component.score.flush()
    return result


def calibrate_parallel(scores, normal, policy: Policy, spec: ParallelGapSpec):
    """Re-estimate two zero-FP branch thresholds on approved normal exposure only."""
    branches = {
        name: fit_policy(
            scores, normal, novelty=True, specialist=name, fraction=0, rate=policy.rate
        )
        for name in ("gap", "gap_missing")
    }
    failures = [f"{name}: {p.reason}" for name, p in branches.items() if not p.feasible]
    if failures:
        return None, spec, branches, failures
    updated = spec.model_copy(
        update=dict(
            legacy_threshold=branches["gap"].specialist_threshold,
            missing_threshold=branches["gap_missing"].specialist_threshold,
        )
    )
    scores["gap_parallel"] = parallel_gap_evidence(
        scores["gap"],
        scores["gap_missing"],
        updated.legacy_threshold,
        updated.missing_threshold,
    )
    fitted = fit_policy(
        scores,
        normal,
        novelty=True,
        specialist="gap_parallel",
        fraction=0,
        rate=policy.rate,
    )
    return fitted, updated, branches, [] if fitted.feasible else [fitted.reason]


def validate_additive(policy: Policy, base: Policy, spec: ParallelGapSpec):
    """Schema 3 binds one allocated base detector and a zero-allowance extension."""
    if (
        not base.feasible
        or not base.novelty
        or base.specialist != "gap"
        or base.classifier_threshold is None
        or base.specialist_threshold is None
        or spec.legacy_threshold != base.specialist_threshold
        or spec.missing_threshold is None
        or policy != replace(base, specialist="gap_additive", specialist_threshold=1)
    ):
        raise ValueError("invalid frozen additive policy/base allocation")


def calibrate_additive(scores, normal, policy: Policy, spec: ParallelGapSpec):
    """Fit the allocated base, then a separate zero-FP missing-ID threshold.

    Profiles and the source allocation remain frozen. Missing-ID calibration
    uses all supported normal rows, including rows already flagged by the base.
    Only the base consumes the one total integer normal-frame FP allowance.
    """
    failures = [
        f"no supported normal exposure: {name}"
        for name in ("classifier", "gap", "gap_missing")
        if not np.any(normal & scores[name].supported)
    ]
    if failures:
        return None, spec, {}, failures
    base = fit_policy(
        scores,
        normal,
        novelty=True,
        specialist="gap",
        fraction=policy.fraction,
        rate=policy.rate,
    )
    threshold = classifier_threshold(
        scores["gap_missing"].score[normal & scores["gap_missing"].supported], 0
    )
    if (
        not base.feasible
        or base.classifier_threshold is None
        or base.specialist_threshold is None
        or threshold is None
    ):
        return (
            None,
            spec,
            {"gap": base},
            [base.reason or "finite supported branch thresholds required"],
        )
    updated = spec.model_copy(
        update=dict(
            legacy_threshold=base.specialist_threshold, missing_threshold=threshold
        )
    )
    scores["gap_additive"] = parallel_gap_evidence(
        scores["gap"],
        scores["gap_missing"],
        updated.legacy_threshold,
        updated.missing_threshold,
    )
    fitted = replace(base, specialist="gap_additive", specialist_threshold=1)
    combined = apply_policy(scores, fitted)[0]
    original = apply_policy(scores, base)[0]
    if not np.array_equal(combined[normal], original[normal]):
        raise ValueError("additive calibration changed base normal-frame decisions")
    validate_additive(fitted, base, updated)
    return fitted, updated, {"gap": base}, []
