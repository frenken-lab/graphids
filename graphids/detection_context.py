"""Frozen adjacent-byte context with same-ID temporal history and backoff.

Only earlier frames and earlier byte positions in the current frame condition a
byte prediction. Query observations never update trained count tables.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from graphids.detection_profiles import (
    BLOCK,
    TRANSITION_MASS,
    _table,
    _totals,
    byte_probabilities,
    lookup,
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
