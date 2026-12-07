"""Fixed normal-only location/scale calibration for frozen payload evidence.

This is source research, not an assessment-system schema or attack probability.
Scoring never reads labels, refits tables, or changes recording history.
"""

from __future__ import annotations

import numpy as np

from graphids.detection import Evidence

MIN_TRAIN = 1024
MIN_CALIBRATION = 128
SCALE_FLOOR = 0.25  # nats per byte; fixed before source access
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
