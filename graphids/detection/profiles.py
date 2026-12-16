"""Frozen normal-behavior profiles and causal scores; no model dependencies.

Historical script entrypoints delegate here. Query history never updates counts.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

import numpy as np

from graphids.data.context import (
    fit_missing_timing_statistics,
    fit_normal_id_profiles,
    fit_timing_statistics,
    id_novelty,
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


def normal_payload_recordings(recordings):
    """Yield verified normal-training payloads; reject conflicting labels."""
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
        yield events


def fit_payload_profiles(recordings, *, block=BLOCK):
    """Count every trusted training byte/pair, resetting history per recording."""
    if block < 1:
        raise ValueError("block must be positive")
    vehicles = {}
    for events in normal_payload_recordings(recordings):
        rec = events.recording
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


def payload_fields(events, lo, hi):
    """Return [rows, 8] positions, preceding bytes, current bytes and validity.

    Previous bytes come from the preceding physical frame of the same CAN ID.
    A missing preceding frame or byte position is encoded as -1. Current bytes
    use int64 for lossless sparse-key arithmetic in both payload scorers.
    """
    arrays = events.arrays
    offsets = np.arange(8)[None]
    prior_rows = events.previous_rows[lo:hi]
    valid = offsets < arrays["lengths"][lo:hi, None]
    prior_valid = (prior_rows >= 0)[:, None] & (
        offsets < arrays["lengths"][prior_rows.clip(0), None]
    )
    previous = np.where(
        prior_valid, arrays["payload"][prior_rows.clip(0)].astype(np.int64), -1
    )
    positions = arrays["ids"][lo:hi, None] * 8 + offsets
    return positions, previous, arrays["payload"][lo:hi].astype(np.int64), valid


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
    for lo in range(0, events.count, block):
        hi = min(events.count, lo + block)
        positions, previous, current, valid = payload_fields(events, lo, hi)
        marginal, transition, position_counts, context_counts = byte_probabilities(
            profile,
            positions,
            previous,
            current,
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
