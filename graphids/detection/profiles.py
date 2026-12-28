"""Causal scores from frozen normal-behavior profiles; query counts never fit."""

from __future__ import annotations

import numpy as np

from graphids.data.context import id_novelty

BLOCK = 65536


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


def lookup(keys, counts, query):
    """Sparse integer lookup; absent states have zero training observations."""
    if not len(keys):
        return np.zeros_like(query, dtype=np.int64)
    index = np.searchsorted(keys, query).clip(0, len(keys) - 1)
    return np.where(keys[index] == query, counts[index], 0)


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
