"""Post-hoc source tradeoffs and retrospective frame-error attribution."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids.detection import PRIMARY_RATE, Evidence, apply_policy, comparison
from graphids.detection_profiles import timing_features


def corroborate_early_gap(gap, signed_gap, byte_evidence, byte_threshold):
    """Require a supported byte anomaly for early gaps; late gaps stay available.

    The caller fits the byte threshold on verified-normal training scores only.
    Classifier and novelty decisions remain independent of this specialist gate.
    """
    if (
        signed_gap.shape != gap.score.shape
        or byte_evidence.score.shape != gap.score.shape
    ):
        raise ValueError("corroboration requires aligned evidence")
    corroborated = (
        byte_evidence.supported & (byte_evidence.score >= byte_threshold)
        if byte_threshold is not None
        else np.zeros(len(gap.score), bool)
    )
    return Evidence(gap.score, gap.supported & ((signed_gap >= 0) | corroborated))


def audit_timing_support(recordings, profiles, *, min_support=32):
    """Compare physical and historical sampled normal-training predecessor pairs.

    Sampling and recording resets match fit_timing_statistics. Gap summaries use
    all physical same-ID predecessors, not the global-stride fitting sample.
    This audit neither fits statistics nor changes frozen profile support.
    """
    if min_support < 1:
        raise ValueError("min_support must be positive")
    rows = {}
    for events in recordings:
        rec = events.recording
        if rec.role != "train_query" or not rec.verified_normal:
            continue
        if not np.all(events.arrays["labels"] == 0):
            raise ValueError("normal-training audit contains nonnormal labels")
        profile = profiles[rec.vehicle]
        ids, times, previous = (
            events.arrays["ids"],
            events.arrays["times"],
            events.previous_rows,
        )
        sample = np.arange(1, events.count, max(1, (events.count + 65535) // 65536))
        sample = sample[previous[sample] >= 0]
        sample_ids, sample_counts = np.unique(ids[sample], return_counts=True)
        sampled = dict(zip(map(int, sample_ids), map(int, sample_counts), strict=True))
        for can_id, count in zip(*np.unique(ids, return_counts=True), strict=True):
            can_id = int(can_id)
            selected = np.flatnonzero((ids == can_id) & (previous >= 0))
            gaps = times[selected] - times[previous[selected]]
            row = rows.setdefault(
                (rec.vehicle, can_id),
                dict(
                    vehicle=rec.vehicle,
                    can_id=can_id,
                    can_id_hex=f"0x{can_id:X}",
                    frames=0,
                    physical_pairs=0,
                    sampled_pairs=0,
                    frozen_normal_id_supported=can_id in profile["ids"],
                    frozen_timing_supported=can_id in profile["timing_ids"],
                    recordings=[],
                ),
            )
            row["frames"] += int(count)
            row["physical_pairs"] += len(selected)
            row["sampled_pairs"] += sampled.get(can_id, 0)
            row["recordings"].append(
                dict(
                    recording=rec.key,
                    source_digest=events.digest,
                    frames=int(count),
                    physical_pairs=len(selected),
                    sampled_pairs=sampled.get(can_id, 0),
                    zero_gap_pairs=int((gaps == 0).sum()),
                    gap_quantiles=dict(
                        zip(
                            ("min", "q25", "median", "q75", "q99", "max"),
                            map(
                                float, np.quantile(gaps, [0, 0.25, 0.5, 0.75, 0.99, 1])
                            ),
                            strict=True,
                        )
                    )
                    if len(gaps)
                    else None,
                )
            )
    for row in rows.values():
        expected = row["sampled_pairs"] >= min_support
        if (
            not row["frozen_normal_id_supported"]
            or row["frozen_timing_supported"] != expected
        ):
            raise ValueError(
                "frozen profile differs from normal-training support audit"
            )
        row["support_status"] = (
            "supported"
            if expected
            else "sampling_limited"
            if row["physical_pairs"] >= min_support
            else "insufficient_physical_pairs"
        )
    return [rows[key] for key in sorted(rows)]


class TradeoffConstraints(BaseModel):
    """Explicit development choices, never an implicit replacement of a policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_fp_increase: float = Field(ge=0, allow_inf_nan=False)
    max_dos_tp_loss: int = Field(default=0, ge=0)


def pareto_frontier(points):
    """Maximize non-DoS TP and minimize all-negative FP on one fixed population.

    Equal coordinates retain every policy. DoS is a separate explicit constraint.
    """
    return sorted(
        p["identifier"]
        for p in points
        if not any(
            q["non_dos_tp"] >= p["non_dos_tp"]
            and q["all_negative_fp"] <= p["all_negative_fp"]
            and (
                q["non_dos_tp"] > p["non_dos_tp"]
                or q["all_negative_fp"] < p["all_negative_fp"]
            )
            for q in points
        )
    )


def tradeoff_report(report, *, rate=PRIMARY_RATE, constraints=None):
    """Analyze frozen candidates without fitting thresholds or mutating selection."""
    rows = [
        r
        for r in report["candidates"]
        if r["policy"]["rate"] == rate and r["policy"]["feasible"]
    ]
    baseline = next(
        (
            r
            for r in rows
            if r["policy"]["novelty"] and r["policy"]["specialist"] is None
        ),
        None,
    )
    if baseline is None:
        raise ValueError("feasible classifier-plus-novelty baseline required")
    expected = {
        axis: tuple(
            baseline[axis][k] for k in ("physical_rows", "positives", "negatives")
        )
        for axis in ("aggregate", "non_dos", "dos", "normal")
    }
    points = []
    for row in rows:
        if any(
            tuple(row[axis][k] for k in ("physical_rows", "positives", "negatives"))
            != counts
            for axis, counts in expected.items()
        ):
            raise ValueError("tradeoff candidates have different populations")
        if row["normal"]["fp"] > row["policy"]["allowed_fp"]:
            raise ValueError("candidate exceeds its normal-frame budget")
        points.append(
            dict(
                identifier=row["identifier"],
                policy=row["policy"].copy(),
                non_dos_tp=row["non_dos"]["tp"],
                non_dos_positives=row["non_dos"]["positives"],
                non_dos_recall=row["non_dos"]["recall"],
                dos_tp=row["dos"]["tp"],
                dos_tp_loss=max(0, baseline["dos"]["tp"] - row["dos"]["tp"]),
                all_negative_fp=row["aggregate"]["fp"],
                normal_fp=row["normal"]["fp"],
                attack_recording_fp=row["attack_recording_negatives"]["fp"],
                component_count=1
                + int(row["policy"]["novelty"])
                + int(row["policy"]["specialist"] is not None),
            )
        )
    if len({p["identifier"] for p in points}) != len(points):
        raise ValueError("duplicate candidate identifiers")
    unconstrained = pareto_frontier(points)
    original_floor = pareto_frontier([p for p in points if p["dos_tp_loss"] == 0])
    result = dict(
        rate=rate,
        baseline=baseline["identifier"],
        original_selected=report["selected"][str(rate)],
        unconstrained_frontier=unconstrained,
        no_dos_loss_frontier=original_floor,
        constraints=constraints.model_dump() if constraints is not None else None,
        constrained_frontier=None,
        recommendation=None,
        points=points,
    )
    if constraints is not None:
        cap = math.floor(
            baseline["aggregate"]["fp"] * (1 + constraints.max_fp_increase)
        )
        eligible = []
        for point in points:
            reasons = []
            if point["all_negative_fp"] > cap:
                reasons.append("all-negative FP cap")
            if point["dos_tp_loss"] > constraints.max_dos_tp_loss:
                reasons.append("DoS TP-loss allowance")
            if (
                point["policy"]["specialist"] is not None
                and point["non_dos_tp"] <= baseline["non_dos"]["tp"]
            ):
                reasons.append("no complementary non-DoS gain")
            point["constraint_exclusions"] = reasons
            if not reasons:
                eligible.append(point)
        result["all_negative_fp_cap"] = cap
        result["constrained_frontier"] = pareto_frontier(eligible)
        if eligible:
            winner = min(
                eligible,
                key=lambda p: (
                    -p["non_dos_tp"],
                    p["all_negative_fp"],
                    p["component_count"],
                    p["identifier"],
                ),
            )
            result["recommendation"] = dict(
                identifier=winner["identifier"],
                policy=winner["policy"].copy(),
                status="post_hoc_source_recommendation_only",
            )
    for point in points:
        point["on_unconstrained_frontier"] = point["identifier"] in unconstrained
        point["on_no_dos_loss_frontier"] = point["identifier"] in original_floor
    return result


def retention_report(reference, candidates):
    """Compare TP counts on identical source families and recordings.

    This is sensitivity analysis for a zero-loss requirement, not an accepted
    selection rule. Count retention does not establish preservation of the same
    detected frames. All candidates must use the reference normal-frame budget.
    """
    axes = ("aggregate", "non_dos", "dos", "normal", "attack_recording_negatives")
    groups = ("by_family", "by_recording")
    population = ("physical_rows", "positives", "negatives", "unknown")
    points = []
    for row in candidates:
        if (
            not row["policy"]["feasible"]
            or row["policy"]["rate"] != reference["policy"]["rate"]
            or row["policy"]["allowed_fp"] != reference["policy"]["allowed_fp"]
            or row["policy"]["normal_frames"] != reference["policy"]["normal_frames"]
        ):
            raise ValueError("retention candidates require the same feasible budget")
        if row["normal"]["fp"] > row["policy"]["allowed_fp"]:
            raise ValueError("candidate exceeds its normal-frame budget")
        for axis in axes:
            if any(row[axis][k] != reference[axis][k] for k in population):
                raise ValueError("retention candidates have different populations")
        point = dict(
            identifier=row["identifier"],
            non_dos_tp=row["non_dos"]["tp"],
            non_dos_tp_delta=row["non_dos"]["tp"] - reference["non_dos"]["tp"],
            all_negative_fp=row["aggregate"]["fp"],
            all_negative_fp_delta=row["aggregate"]["fp"] - reference["aggregate"]["fp"],
            normal_fp=row["normal"]["fp"],
        )
        for axis in groups:
            if row[axis].keys() != reference[axis].keys():
                raise ValueError("retention candidates have different groups")
            changes = {}
            for key, counts in row[axis].items():
                original = reference[axis][key]
                if any(counts[k] != original[k] for k in population):
                    raise ValueError(
                        "retention candidates have different group populations"
                    )
                changes[key] = dict(
                    positives=counts["positives"],
                    tp=counts["tp"],
                    tp_delta=counts["tp"] - original["tp"],
                    fp_delta=counts["fp"] - original["fp"],
                )
            for field in (*population, "tp", "fp"):
                if sum(v[field] for v in row[axis].values()) != row["aggregate"][field]:
                    raise ValueError("retention groups do not partition the population")
            point[axis] = changes
        point["family_tp_losses"] = {
            k: -v["tp_delta"]
            for k, v in point["by_family"].items()
            if v["tp_delta"] < 0
        }
        point["recording_tp_losses"] = {
            k: -v["tp_delta"]
            for k, v in point["by_recording"].items()
            if v["tp_delta"] < 0
        }
        points.append(point)
    if len({p["identifier"] for p in points}) != len(points):
        raise ValueError("duplicate candidate identifiers")
    result = dict(reference=reference["identifier"], points=points)
    for level in ("family", "recording"):
        retained = [p for p in points if not p[f"{level}_tp_losses"]]
        result[f"{level}_retaining"] = sorted(p["identifier"] for p in retained)
        result[f"{level}_retaining_frontier"] = pareto_frontier(retained)
        result[f"{level}_retaining_improvements"] = sorted(
            p["identifier"]
            for p in retained
            if p["non_dos_tp_delta"] >= 0
            and p["all_negative_fp_delta"] <= 0
            and (p["non_dos_tp_delta"] > 0 or p["all_negative_fp_delta"] < 0)
        )
    return result


def nearest_attack_distance(times, labels):
    """Retrospective distance to labeled positive frames, not incident extent."""
    times, labels = np.asarray(times), np.asarray(labels)
    if (
        times.ndim != 1
        or labels.shape != times.shape
        or not np.isfinite(times).all()
        or (np.diff(times) < 0).any()
        or not np.isin(labels, [-1, 0, 1]).all()
    ):
        raise ValueError("valid ordered timestamps and aligned labels required")
    attacks = times[labels == 1]
    if not len(attacks):
        return np.full(len(times), np.inf)
    position = np.searchsorted(attacks, times)
    before = np.abs(times - attacks[(position - 1).clip(0, len(attacks) - 1)])
    after = np.abs(times - attacks[position.clip(0, len(attacks) - 1)])
    return np.minimum(before, after)


def attribute_recording(
    events,
    evidence,
    baseline,
    candidate,
    timing_profiles,
    *,
    near_attack_seconds=0.1,
    examples_per_category=3,
):
    """Count changed errors by ID, signed timing, support, and label proximity.

    Future labels may affect proximity metadata only. They never enter detector
    scores, thresholds, or decisions. Examples are earliest rows, not a sample.
    """
    if (
        not math.isfinite(near_attack_seconds)
        or near_attack_seconds < 0
        or examples_per_category < 0
    ):
        raise ValueError("invalid proximity window or example limit")
    n = events.count
    if any(v.score.shape != (n,) for v in evidence.values()):
        raise ValueError("evidence/recording row counts differ")
    predicted, reasons = apply_policy(evidence, candidate)
    original, original_reasons = apply_policy(evidence, baseline)
    arrays, rec = events.arrays, events.recording
    labels = arrays["labels"]
    positive, negative = labels == 1, labels == 0
    categories = dict(
        new_fp=predicted & ~original & negative,
        removed_fp=original & ~predicted & negative,
        gained_tp=predicted & ~original & positive,
        lost_tp=original & ~predicted & positive,
        remaining_miss=~predicted & positive,
        shared_fp=predicted & original & negative,
        shared_tp=predicted & original & positive,
    )
    profile = timing_profiles.get(rec.vehicle)
    signed, gap = np.zeros(n), np.zeros(n)
    supported = np.zeros(n, bool)
    if profile is not None:
        timing = timing_features(
            events,
            np.asarray(profile["timing_ids"], dtype=np.int64),
            np.asarray(profile["timing_statistics"]),
        )
        signed, gap, supported = (
            timing["normalized_gap"],
            timing["gap_seconds"],
            timing["timing_supported"],
        )
    # Direction is relative to the training log-gap median, after the historical clip.
    directions = ("unsupported", "early", "at_center", "late")
    direction = np.zeros(n, dtype=np.int8)
    direction[supported & (signed < 0)] = 1
    direction[supported & (signed == 0)] = 2
    direction[supported & (signed > 0)] = 3
    distance = nearest_attack_distance(arrays["times"], labels)
    proximities = (
        "no_labeled_attacks",
        "near_labeled_attack",
        "far_from_labeled_attack",
    )
    proximity = np.zeros(n, dtype=np.int8)
    proximity[np.isfinite(distance) & (distance <= near_attack_seconds)] = 1
    proximity[np.isfinite(distance) & (distance > near_attack_seconds)] = 2
    encoded = arrays["ids"].astype(np.int64) * 12 + direction * 3 + proximity
    _, first, inverse, counts = np.unique(
        encoded, return_index=True, return_inverse=True, return_counts=True
    )
    count_masks = categories | dict(
        positives=positive,
        negatives=negative,
        unknown=labels < 0,
        gap_supported=supported,
        byte_supported=evidence["byte_transition"].supported,
        novelty_supported=evidence["novelty"].supported,
    )
    totals = {
        name: np.bincount(inverse[mask], minlength=len(first))
        for name, mask in count_masks.items()
    }
    groups = [
        dict(
            can_id=int(arrays["ids"][row]),
            can_id_hex=f"0x{int(arrays['ids'][row]):X}",
            direction=directions[int(direction[row])],
            proximity=proximities[int(proximity[row])],
            physical_rows=int(counts[i]),
            **{name: int(values[i]) for name, values in totals.items()},
        )
        for i, row in enumerate(first)
    ]
    examples = []
    for category, mask in categories.items():
        for row in np.flatnonzero(mask)[:examples_per_category]:
            examples.append(
                dict(
                    category=category,
                    row=int(row),
                    timestamp=float(arrays["times"][row]),
                    can_id_hex=f"0x{int(arrays['ids'][row]):X}",
                    label=int(labels[row]),
                    direction=directions[int(direction[row])],
                    proximity=proximities[int(proximity[row])],
                    nearest_labeled_attack_seconds=float(distance[row])
                    if np.isfinite(distance[row])
                    else None,
                    gap_seconds=float(gap[row]) if profile is not None else None,
                    normalized_gap=float(signed[row]) if supported[row] else None,
                    scores={
                        name: float(e.score[row]) if e.supported[row] else None
                        for name, e in evidence.items()
                    },
                    baseline_reasons={
                        name: bool(value[row])
                        for name, value in original_reasons.items()
                    },
                    candidate_reasons={
                        name: bool(value[row]) for name, value in reasons.items()
                    },
                )
            )
    summary = {name: int(mask.sum()) for name, mask in count_masks.items()}
    summary.update(
        comparison(predicted, original, labels),
        physical_rows=n,
        gap_unsupported_misses=int((categories["remaining_miss"] & ~supported).sum()),
        byte_unsupported_misses=int(
            (
                categories["remaining_miss"] & ~evidence["byte_transition"].supported
            ).sum()
        ),
    )
    return dict(
        recording=rec.key,
        vehicle=rec.vehicle,
        source_digest=events.digest,
        baseline=baseline.identifier,
        candidate=candidate.identifier,
        summary=summary,
        groups=groups,
        examples=examples,
    )
