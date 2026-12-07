"""Frozen normal ID, timing, byte and calibration profiles; causal scoring."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids.data.context import (
    fit_missing_timing_statistics,
    fit_normal_id_profiles,
    fit_timing_statistics,
    id_novelty,
    previous_rows,
)
from graphids.detection.artifacts import Artifact, verify_link
from graphids.detection.core import (
    Evidence,
    Policy,
    apply_policy,
    classifier_threshold,
    fit_policy,
    parallel_gap_evidence,
)

BLOCK = 65536


def extend_timing_support(
    recordings, profiles, *, min_support=32, max_pairs_per_recording=65536
):
    """Add normal-training-supported IDs without altering existing fitted values.

    Opt-in specialist experiment only; checkpoint-owned timing normalizers and
    the historical fit_controls function retain their original behavior.
    """
    recordings = tuple(recordings)
    result = deepcopy(profiles)
    for vehicle, profile in result.items():
        records = [e for e in recordings if e.recording.vehicle == vehicle]
        keys, statistics = fit_missing_timing_statistics(
            records,
            profile["timing_ids"],
            min_support=min_support,
            max_pairs_per_recording=max_pairs_per_recording,
        )
        existing = np.asarray(profile["timing_statistics"])
        ids = np.concatenate([profile["timing_ids"], keys]).astype(np.int64)
        order = np.argsort(ids)
        profile["timing_ids"] = ids[order].tolist()
        profile["timing_statistics"] = np.concatenate(
            [existing[:2], np.concatenate([existing[2:], statistics])[order]]
        ).tolist()
        profile["timing_support_extension"] = dict(
            method="per_id_evenly_spaced_normal_training_pairs",
            min_support=min_support,
            max_pairs_per_recording=max_pairs_per_recording,
            added_ids=keys.tolist(),
        )
    return result


def byte_keys(events, lo, hi, *, transition=False):
    arrays = events.arrays
    ids, payload = arrays["ids"][lo:hi], arrays["payload"][lo:hi]
    positions = np.arange(8)[None]
    valid = positions < arrays["lengths"][lo:hi, None]
    valid &= events.recording.payload_length_verified
    keys = (ids[:, None] * 8 + positions) * 256 + payload
    if transition:
        previous = events.previous_rows[lo:hi]
        prior = previous.clip(0)
        valid &= (previous >= 0)[:, None] & (positions < arrays["lengths"][prior, None])
        keys = (
            (ids[:, None] * 8 + positions) * 256 + arrays["payload"][prior]
        ) * 256 + payload
    return keys, valid


def timing_features(events, ids, statistics):
    previous = events.previous_rows
    seen = previous >= 0
    gaps = np.where(
        seen, events.arrays["times"] - events.arrays["times"][previous.clip(0)], 0
    )
    return normalize_gaps(events.arrays["ids"], gaps, seen, ids, statistics)


def normalize_gaps(event_ids, gaps, seen, ids, statistics):
    """Apply frozen timing tables to causal gaps, including first-occurrence masks."""
    position = np.searchsorted(ids, event_ids).clip(0, max(0, len(ids) - 1))
    supported = seen & (ids[position] == event_ids) if len(ids) else np.zeros_like(seen)
    index = np.where(supported, position + 2, 1)
    scale, center, spread, clip = statistics[index].T
    normalized = np.where(
        seen, (np.log1p(np.minimum(gaps, clip) / scale) - center) / spread, 0
    )
    return dict(
        first_seen=~seen,
        timing_supported=supported,
        timing_fallback=seen & ~supported,
        timing_clipped=seen & (gaps > clip),
        gap_seconds=gaps,
        normalized_gap=normalized,
    )


MARGINAL_MASS = 1.0


TRANSITION_MASS = 32.0


TABLES = ("marginal", "position", "transition", "context")


def _table(counts):
    keys = np.array(sorted(counts), dtype=np.int64)
    return keys, np.array([counts[int(k)] for k in keys], dtype=np.int64)


def _totals(keys, counts):
    parents, inverse = np.unique(keys // 256, return_inverse=True)
    totals = np.zeros(len(parents), dtype=np.int64)
    np.add.at(totals, inverse, counts)
    return parents, totals


def lookup(keys, counts, query):
    """Sparse integer lookup; absent states have zero training observations."""
    if not len(keys):
        return np.zeros_like(query, dtype=np.int64)
    index = np.searchsorted(keys, query).clip(0, len(keys) - 1)
    return np.where(keys[index] == query, counts[index], 0)


def fit_payload_profiles(recordings, *, block=BLOCK):
    """Count every trusted training byte/pair, resetting history per recording."""
    if block < 1:
        raise ValueError("block must be positive")
    vehicles = {}
    for events in recordings:
        rec = events.recording
        if (
            rec.role != "train_query"
            or not rec.verified_normal
            or not rec.payload_length_verified
        ):
            continue
        if not np.all(events.arrays["labels"] == 0):
            raise ValueError("verified-normal training contains nonnormal labels")
        profile = vehicles.setdefault(
            rec.vehicle,
            dict(
                marginal=Counter(),
                transition=Counter(),
                recordings=[],
                rows=0,
            ),
        )
        profile["recordings"].append(rec.key)
        profile["rows"] += events.count
        for lo in range(0, events.count, block):
            hi = min(events.count, lo + block)
            for name in ("marginal", "transition"):
                keys, valid = byte_keys(events, lo, hi, transition=name == "transition")
                unique, counts = np.unique(keys[valid], return_counts=True)
                profile[name].update(
                    {int(k): int(c) for k, c in zip(unique, counts, strict=True)}
                )
    if not vehicles:
        raise ValueError("verified-normal payload training required")
    for profile in vehicles.values():
        for name, parent in (("marginal", "position"), ("transition", "context")):
            keys, counts = _table(profile.pop(name))
            profile[f"{name}_keys"], profile[f"{name}_counts"] = keys, counts
            profile[f"{parent}_keys"], profile[f"{parent}_counts"] = _totals(
                keys, counts
            )
    return vehicles


def byte_probabilities(profile, positions, previous, current):
    """Predictive probabilities with uniform -> marginal -> transition backoff.

    positions = CAN_ID * 8 + byte_offset; previous=-1 means unavailable history.
    The current byte indexes a frozen predictive distribution, never its counts.
    """
    position_counts = lookup(
        profile["position_keys"], profile["position_counts"], positions
    )
    marginal_counts = lookup(
        profile["marginal_keys"], profile["marginal_counts"], positions * 256 + current
    )
    marginal = (marginal_counts + MARGINAL_MASS / 256) / (
        position_counts + MARGINAL_MASS
    )
    contexts = positions * 256 + previous.clip(0)
    context_counts = np.where(
        previous >= 0,
        lookup(profile["context_keys"], profile["context_counts"], contexts),
        0,
    )
    pair_counts = np.where(
        previous >= 0,
        lookup(
            profile["transition_keys"],
            profile["transition_counts"],
            contexts * 256 + current,
        ),
        0,
    )
    transition = (pair_counts + TRANSITION_MASS * marginal) / (
        context_counts + TRANSITION_MASS
    )
    return marginal, transition, position_counts, context_counts


def payload_scores(events, profiles, *, block=BLOCK):
    """Mean byte NLL; abstain unless every current valid position is trained.

    First occurrences and missing preceding byte positions use the marginal
    distribution. Unknown labels and attacks still supply preceding observations,
    but no query row ever updates fitted counts. Missing/unverified payloads,
    untrained positions and unprofiled vehicles abstain for both controls.
    """
    if block < 1:
        raise ValueError("block must be positive")
    result = dict(
        byte_marginal=np.zeros(events.count),
        byte_transition=np.zeros(events.count),
        byte_supported=np.zeros(events.count, bool),
        byte_backoff=np.zeros(events.count, bool),
        byte_fully_conditioned=np.zeros(events.count, bool),
        byte_scored_bytes=np.zeros(events.count, dtype=np.uint8),
        byte_context_bytes=np.zeros(events.count, dtype=np.uint8),
    )
    profile = profiles.get(events.recording.vehicle)
    if profile is None or not events.recording.payload_length_verified:
        return result
    offsets = np.arange(8)[None]
    arrays = events.arrays
    for lo in range(0, events.count, block):
        hi = min(events.count, lo + block)
        prior_rows = events.previous_rows[lo:hi]
        valid = offsets < arrays["lengths"][lo:hi, None]
        prior_valid = (prior_rows >= 0)[:, None] & (
            offsets < arrays["lengths"][prior_rows.clip(0), None]
        )
        previous = np.where(
            prior_valid, arrays["payload"][prior_rows.clip(0)].astype(np.int64), -1
        )
        positions = arrays["ids"][lo:hi, None] * 8 + offsets
        marginal, transition, position_counts, context_counts = byte_probabilities(
            profile,
            positions,
            previous,
            arrays["payload"][lo:hi],
        )
        length = valid.sum(-1)
        supported = (length > 0) & ((position_counts > 0) | ~valid).all(-1)
        contexts = (valid & (context_counts > 0)).sum(-1)
        for name, probability in (
            ("byte_marginal", marginal),
            ("byte_transition", transition),
        ):
            score = -(np.log(probability) * valid).sum(-1) / length.clip(1)
            result[name][lo:hi] = np.where(supported, score, 0)
        result["byte_supported"][lo:hi] = supported
        result["byte_backoff"][lo:hi] = supported & (contexts < length)
        result["byte_fully_conditioned"][lo:hi] = supported & (contexts == length)
        result["byte_scored_bytes"][lo:hi] = np.where(supported, length, 0)
        result["byte_context_bytes"][lo:hi] = np.where(supported, contexts, 0)
    return result


def save_profiles(profiles, output=None):
    """Compact JSON summaries and lossless sparse integer count artifacts."""
    summaries = {}
    for vehicle, profile in profiles.items():
        summary = {name: profile[name] for name in ("recordings", "rows")}
        summary.update(
            positions=len(profile["position_keys"]),
            marginal_states=len(profile["marginal_keys"]),
            transition_states=len(profile["transition_keys"]),
            contexts=len(profile["context_keys"]),
            training_bytes=int(profile["position_counts"].sum()),
            training_pairs=int(profile["context_counts"].sum()),
        )
        if output is not None:
            path = output / f"payload-profile-{len(summaries):02d}.npz"
            np.savez_compressed(
                path,
                **{
                    f"{name}_{part}": profile[f"{name}_{part}"]
                    for name in TABLES
                    for part in ("keys", "counts")
                },
            )
            summary["file"] = path.name
        summaries[vehicle] = summary
    return summaries


def fit_controls(recordings, *, min_support=32):
    """Freeze vehicle-local ID sets and robust gap tables on trusted training only."""
    if min_support < 1:
        raise ValueError("min_support must be positive")
    recordings = tuple(recordings)
    id_profiles = fit_normal_id_profiles(recordings)
    vehicles = {}
    for events in recordings:
        rec = events.recording
        if rec.role == "train_query" and rec.verified_normal:
            if not np.all(events.arrays["labels"] == 0):
                raise ValueError("verified-normal training contains nonnormal labels")
            vehicles.setdefault(rec.vehicle, []).append(events)
    if not vehicles:
        raise ValueError("verified-normal training required")
    return {
        vehicle: dict(
            recordings=[r.recording.key for r in records],
            rows=sum(r.count for r in records),
            ids=id_profiles[vehicle]["ids"],
            timing_ids=keys.tolist(),
            timing_statistics=statistics.tolist(),
        )
        for vehicle, records in vehicles.items()
        for keys, statistics in [
            fit_timing_statistics(records, min_support=min_support)
        ]
    }


def control_scores(events, profiles):
    """Read preceding same-ID times; never update normal profiles from query rows.

    Unprofiled vehicles abstain. Gap control also abstains on first occurrences
    and IDs with fewer than min_support sampled training pairs. No pooled-ID
    fallback is used. Unsupported scores are zero and cannot raise an alarm.
    """
    profile = profiles.get(events.recording.vehicle)
    first = events.previous_rows < 0
    known = (
        np.isin(events.arrays["ids"], profile["ids"])
        if profile
        else np.zeros(events.count, bool)
    )
    novelty, novelty_support = id_novelty(
        events.arrays["ids"], events.recording.vehicle, profiles
    )
    gap_support = np.zeros(events.count, bool)
    gap = np.zeros(events.count)
    if profile:
        timing = timing_features(
            events,
            np.asarray(profile["timing_ids"], dtype=np.int64),
            np.asarray(profile["timing_statistics"]),
        )
        gap_support = timing["timing_supported"]
        gap[gap_support] = np.abs(timing["normalized_gap"][gap_support])
    return dict(
        id_novelty=novelty.astype(float),
        id_novelty_supported=novelty_support,
        gap=gap,
        gap_supported=gap_support,
        known_id=known,
        first_seen=first,
    )


def context_fields(events, lo, hi):
    """Return [rows, 8] byte coordinates, observations and causal contexts.

    Radix 257 encodes missing=-1 as zero and each observed byte as value+1.
    Even a 29-bit CAN ID fits the complete joint key in signed int64.
    """
    arrays = events.arrays
    offsets = np.arange(8)[None]
    payload = arrays["payload"][lo:hi].astype(np.int64)
    valid = offsets < arrays["lengths"][lo:hi, None]
    positions = arrays["ids"][lo:hi, None] * 8 + offsets
    rows = events.previous_rows[lo:hi]
    prior_valid = (rows >= 0)[:, None] & (
        offsets < arrays["lengths"][rows.clip(0), None]
    )
    previous = np.where(
        prior_valid, arrays["payload"][rows.clip(0)].astype(np.int64), -1
    )
    neighbor = np.concatenate(
        [np.full((hi - lo, 1), -1, dtype=np.int64), payload[:, :-1]], axis=1
    )
    contexts = (positions * 257 + previous + 1) * 257 + neighbor + 1
    return positions, previous, payload, contexts, valid


def fit_context_profiles(recordings, base_training, *, block=BLOCK):
    """Count adjacent-byte contexts on exactly the base's normal training cohort."""
    if block < 1:
        raise ValueError("block must be positive")
    profiles = {}
    for events in recordings:
        rec = events.recording
        if (
            rec.role != "train_query"
            or not rec.verified_normal
            or not rec.payload_length_verified
        ):
            continue
        if np.any(events.arrays["labels"] != 0):
            raise ValueError("verified-normal training contains nonnormal labels")
        profile = profiles.setdefault(
            rec.vehicle, dict(counts=Counter(), recordings=[], rows=0)
        )
        profile["recordings"].append(rec.key)
        profile["rows"] += events.count
        for lo in range(0, events.count, block):
            hi = min(lo + block, events.count)
            _, _, current, contexts, valid = context_fields(events, lo, hi)
            valid[:, 0] = False  # The first byte keeps the existing temporal model.
            keys, counts = np.unique(
                (contexts * 256 + current)[valid], return_counts=True
            )
            profile["counts"].update(
                {int(k): int(n) for k, n in zip(keys, counts, strict=True)}
            )
    if not profiles:
        raise ValueError("verified-normal payload training required")
    if profiles.keys() != base_training.keys():
        raise ValueError("context and base training vehicles differ")
    for vehicle, profile in profiles.items():
        if any(profile[k] != base_training[vehicle][k] for k in ("recordings", "rows")):
            raise ValueError("context and base normal-training cohort differs")
        profile["joint_keys"], profile["joint_counts"] = _table(profile.pop("counts"))
        profile["context_keys"], profile["context_counts"] = _totals(
            profile["joint_keys"], profile["joint_counts"]
        )
    return profiles


def context_scores(events, profiles, base_profiles, *, block=BLOCK):
    """Mean byte NLL with mass-32 backoff to frozen temporal probabilities.

    First bytes retain the temporal probability. Unseen contexts back off to
    that probability exactly. Missing or untrained current positions abstain,
    matching the base payload model's frame support rule.
    """
    if block < 1:
        raise ValueError("block must be positive")
    result = dict(
        byte_context=np.zeros(events.count),
        byte_transition=np.zeros(events.count),
        supported=np.zeros(events.count, bool),
        context_complete=np.zeros(events.count, bool),
        context_positions=np.zeros(events.count, dtype=np.uint8),
        observed_context_positions=np.zeros(events.count, dtype=np.uint8),
    )
    profile = profiles.get(events.recording.vehicle)
    base = base_profiles.get(events.recording.vehicle)
    if profile is None or base is None or not events.recording.payload_length_verified:
        return result
    for lo in range(0, events.count, block):
        hi = min(lo + block, events.count)
        positions, previous, current, contexts, valid = context_fields(events, lo, hi)
        _, temporal, trained, _ = byte_probabilities(base, positions, previous, current)
        context_counts = lookup(
            profile["context_keys"], profile["context_counts"], contexts
        )
        joint_counts = lookup(
            profile["joint_keys"], profile["joint_counts"], contexts * 256 + current
        )
        contextual = (joint_counts + TRANSITION_MASS * temporal) / (
            context_counts + TRANSITION_MASS
        )
        contextual[:, 0] = temporal[:, 0]
        length = valid.sum(-1)
        supported = (length > 0) & ((trained > 0) | ~valid).all(-1)
        eligible = valid.copy()
        eligible[:, 0] = False
        context_positions = eligible.sum(-1)
        observed = (eligible & (context_counts > 0)).sum(-1)
        for name, probability in (
            ("byte_context", contextual),
            ("byte_transition", temporal),
        ):
            nll = -(np.log(probability) * valid).sum(-1) / length.clip(1)
            result[name][lo:hi] = np.where(supported, nll, 0)
        result["supported"][lo:hi] = supported
        result["context_positions"][lo:hi] = np.where(supported, context_positions, 0)
        result["observed_context_positions"][lo:hi] = np.where(supported, observed, 0)
        result["context_complete"][lo:hi] = (
            supported & (context_positions > 0) & (observed == context_positions)
        )
    return result


MIN_TRAIN = 1024


MIN_CALIBRATION = 128


SCALE_FLOOR = 0.25


ARMS = ("byte_transition", "byte_context")


def strata(events):
    """Collision-free (29-bit CAN ID, physical payload length) coordinates."""
    return events.arrays["ids"].astype(np.int64) * 9 + events.arrays["lengths"]


def trusted(events, role):
    rec = events.recording
    if rec.role != role or not rec.verified_normal or not rec.payload_length_verified:
        return False
    if np.any(events.arrays["labels"] != 0):
        raise ValueError("verified-normal exposure contains nonnormal labels")
    return True


def fit_normalization(recordings, evidence):
    """Fit mean/population SD on supported trusted training scores only.

    Training scores are resubstitution scores from already frozen byte models.
    The pooled two-pass variance is stable even for almost constant strata.
    Low-exposure groups are retained for accounting but cannot score queries.
    """
    collected, cohort = {}, []
    for key, events in recordings.items():
        if not trusted(events, "train_query"):
            continue
        cohort.append(
            dict(recording=key, source_digest=events.digest, rows=events.count)
        )
        codes = strata(events)
        for name in ARMS:
            component = evidence[key][name]
            for code in np.unique(codes[component.supported]):
                selected = component.supported & (codes == code)
                group = (events.recording.vehicle, int(code), name)
                collected.setdefault(group, []).append(component.score[selected])
    if not collected:
        raise ValueError("supported verified-normal payload training required")
    groups = []
    for (vehicle, code, name), parts in sorted(collected.items()):
        values = np.concatenate(parts)
        mean, sd = float(values.mean()), float(values.std(ddof=0))
        groups.append(
            dict(
                vehicle=vehicle,
                can_id=code // 9,
                length=code % 9,
                arm=name,
                train_frames=len(values),
                mean=mean,
                population_sd=sd,
                scale=max(sd, SCALE_FLOOR),
                calibration_frames=0,
                eligible=False,
            )
        )
    return dict(
        schema_version=1,
        min_train=MIN_TRAIN,
        min_calibration=MIN_CALIBRATION,
        scale_floor=SCALE_FLOOR,
        training=cohort,
        groups=groups,
    )


def qualify_normalization(profile, recordings, evidence):
    """Require normal calibration exposure per group; no attack rows count.

    Return a new profile. No validation scores enter location or scale fitting.
    """
    counts = {}
    for key, events in recordings.items():
        if not trusted(events, "val_query"):
            continue
        codes = strata(events)
        for name in ARMS:
            component = evidence[key][name]
            unique, sizes = np.unique(codes[component.supported], return_counts=True)
            for code, size in zip(unique, sizes, strict=True):
                group = (events.recording.vehicle, int(code), name)
                counts[group] = counts.get(group, 0) + int(size)
    groups = []
    for row in profile["groups"]:
        n = counts.get(
            (row["vehicle"], row["can_id"] * 9 + row["length"], row["arm"]), 0
        )
        groups.append(
            row
            | dict(
                calibration_frames=n,
                eligible=row["train_frames"] >= MIN_TRAIN and n >= MIN_CALIBRATION,
            )
        )
    return profile | dict(groups=groups)


def normalize_scores(events, evidence, profile):
    """Apply frozen per-vehicle/ID/length z scores, abstaining without exposure."""
    codes = strata(events)
    result = {}
    for name in ARMS:
        values, supported = np.zeros(events.count), np.zeros(events.count, bool)
        if events.recording.payload_length_verified:
            for row in profile["groups"]:
                if (
                    row["arm"] != name
                    or row["vehicle"] != events.recording.vehicle
                    or not row["eligible"]
                ):
                    continue
                selected = (codes == row["can_id"] * 9 + row["length"]) & evidence[
                    name
                ].supported
                values[selected] = (evidence[name].score[selected] - row["mean"]) / row[
                    "scale"
                ]
                supported[selected] = True
        result[name + "_normalized"] = Evidence(values, supported)
    return result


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
