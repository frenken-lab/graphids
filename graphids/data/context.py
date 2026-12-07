"""Causal observation indices and training-only timing statistics."""

import numpy as np


def fit_normal_id_profiles(recordings):
    """Vehicle-local ID sets from verified-normal training queries only."""
    profiles = {}
    for events in recordings:
        rec = events.recording
        if rec.role != "train_query" or not rec.verified_normal:
            continue
        if not rec.vehicle:
            raise ValueError("normal ID profiles need explicit vehicle identity")
        if not np.all(events.arrays["labels"] == 0):
            raise ValueError("verified-normal training contains nonnormal labels")
        profile = profiles.setdefault(
            rec.vehicle, dict(recordings=[], rows=0, ids=set())
        )
        profile["recordings"].append(rec.key)
        profile["rows"] += len(events.arrays["ids"])
        profile["ids"].update(map(int, np.unique(events.arrays["ids"])))
    if not profiles:
        raise ValueError("verified-normal training required")
    return {
        vehicle: profile | dict(ids=sorted(profile["ids"]))
        for vehicle, profile in profiles.items()
    }


def id_novelty(ids, vehicle, profiles):
    """Fixed novelty rule; an unprofiled vehicle abstains on every frame."""
    profile = profiles.get(vehicle)
    supported = np.full(len(ids), profile is not None, dtype=bool)
    novel = supported & ~np.isin(ids, profile["ids"] if profile is not None else [])
    return novel, supported


def previous_rows(ids):
    """Previous physical row of each ID, independent of chunk boundaries."""
    order = np.argsort(ids, kind="stable")
    same = ids[order[1:]] == ids[order[:-1]]
    previous = np.full(len(ids), -1, dtype=np.int64)
    previous[order[1:][same]] = order[:-1][same]
    return previous


def _timing_statistics(gaps):
    """Scale, log median, log IQR, and training 99.9th-percentile clip."""
    positive = gaps[gaps > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    clip = max(float(np.quantile(gaps, 0.999)), scale)
    values = np.log1p(np.minimum(gaps, clip) / scale)
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    spread = float(q75 - q25)
    return scale, median, spread if spread >= 1e-6 else 1.0, clip


def fit_timing_statistics(recordings, *, min_support=32):
    """Fit only verified-normal train-query rows, never selection/target traffic.

    Deterministic evenly spaced rows cap sampling at 65,536 per recording.
    ID support counts refer to these sampled, observed predecessor pairs.
    Rows without a preceding bus/ID observation are excluded from fitting.
    """
    bus, gaps, ids = [], [], []
    for events in recordings:
        rec = events.recording
        if rec.role != "train_query" or not rec.verified_normal:
            continue
        times, event_ids = events.arrays["times"], events.arrays["ids"]
        rows = np.arange(1, events.count, max(1, (events.count + 65535) // 65536))
        if not len(rows):
            continue
        bus.append(times[rows] - times[rows - 1])
        previous = events.previous_rows
        if previous is None:
            previous = previous_rows(event_ids)
        rows = rows[previous[rows] >= 0]
        gaps.append(times[rows] - times[previous[rows]])
        ids.append(event_ids[rows])
    if not bus:
        raise ValueError("timing normalization requires verified-normal training pairs")
    bus = np.concatenate(bus)
    gaps = np.concatenate(gaps)
    ids = np.concatenate(ids)
    # A training cohort with no repeated IDs can still normalize bus timing.
    statistics = [
        _timing_statistics(bus),
        _timing_statistics(gaps if len(gaps) else bus),
    ]
    supported = []
    for key in np.unique(ids):
        selected = gaps[ids == key]
        if len(selected) >= min_support:
            supported.append(key)
            statistics.append(_timing_statistics(selected))
    return np.asarray(supported, dtype=np.int64), np.asarray(
        statistics, dtype=np.float64
    )


def fit_vehicle_timing_statistics(recordings, *, min_support=32):
    """Vehicle-local ID tables and same-vehicle pooled-gap fallback, TRAIN only.

    The numeric namespace is a sorted vehicle ordinal plus the lossless 29-bit
    CAN ID. Vehicle names select statistics and never become learned features.
    """
    groups = {}
    for events in recordings:
        rec = events.recording
        if rec.role == "train_query" and rec.verified_normal:
            if not isinstance(rec.vehicle, str) or not rec.vehicle:
                raise ValueError(
                    "vehicle timing fit requires nonempty vehicle metadata"
                )
            groups.setdefault(rec.vehicle, []).append(events)
    if not groups:
        raise ValueError("vehicle timing requires verified-normal training recordings")
    names = tuple(sorted(groups))
    keys, statistics, fallbacks = [], [], []
    for index, name in enumerate(names):
        ids, fitted = fit_timing_statistics(groups[name], min_support=min_support)
        keys.append(ids + index * 2**29)
        statistics.append(fitted[2:])
        fallbacks.append(fitted[1])
    return (
        names,
        np.concatenate(keys),
        np.concatenate(statistics),
        np.asarray(fallbacks),
    )


def fit_missing_timing_statistics(
    recordings, existing_ids, *, min_support=32, max_pairs_per_recording=65536
):
    """Fit additional IDs using bounded per-ID normal-training pair samples.

    This specialist extension leaves the historical global-stride fit intact.
    Each recording resets predecessors. Sampling selects evenly spaced physical
    same-ID pairs, retaining all pairs when below the cap.
    """
    if min_support < 1 or max_pairs_per_recording < min_support:
        raise ValueError("pair cap must cover the positive minimum support")
    excluded = set(map(int, existing_ids))
    samples = {}
    for events in recordings:
        rec = events.recording
        if rec.role != "train_query" or not rec.verified_normal:
            continue
        if not np.all(events.arrays["labels"] == 0):
            raise ValueError("verified-normal training contains nonnormal labels")
        ids, times = events.arrays["ids"], events.arrays["times"]
        previous = events.previous_rows
        if previous is None:
            previous = previous_rows(ids)
        for key in np.unique(ids):
            if int(key) in excluded:
                continue
            rows = np.flatnonzero((ids == key) & (previous >= 0))
            if not len(rows):
                continue
            indices = np.linspace(
                0,
                len(rows) - 1,
                min(len(rows), max_pairs_per_recording),
                dtype=np.int64,
            )
            chosen = rows[indices]
            samples.setdefault(int(key), []).append(
                times[chosen] - times[previous[chosen]]
            )
    keys, statistics = [], []
    for key, parts in sorted(samples.items()):
        gaps = np.concatenate(parts)
        if len(gaps) >= min_support:
            keys.append(key)
            statistics.append(_timing_statistics(gaps))
    return np.asarray(keys, dtype=np.int64), np.asarray(
        statistics, dtype=np.float64
    ).reshape(-1, 4)
