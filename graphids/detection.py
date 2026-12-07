"""Independent evidence and frozen OR decisions, separate from model training."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

PRIMARY_RATE = 1e-4
BUDGETS = (0.0, 1e-5, PRIMARY_RATE, 1e-3)
FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Evidence:
    """One scalar and explicit support per physical frame, without labels."""

    score: np.ndarray
    supported: np.ndarray

    def __post_init__(self):
        if self.score.ndim != 1 or self.supported.shape != self.score.shape:
            raise ValueError("evidence requires aligned one-dimensional arrays")
        if self.supported.dtype != np.bool_:
            raise ValueError("evidence support must be boolean")
        if not np.isfinite(self.score[self.supported]).all():
            raise ValueError("supported evidence must be finite")


@dataclass(frozen=True)
class Policy:
    novelty: bool = False
    specialist: str | None = None
    fraction: float = 0.0
    rate: float = PRIMARY_RATE
    classifier_threshold: float | None = None
    specialist_threshold: float | None = None
    feasible: bool = True
    reason: str = ""
    normal_frames: int = 0
    allowed_fp: int = 0
    achieved_fp: int = 0

    def __post_init__(self):
        if self.rate not in BUDGETS or self.fraction not in FRACTIONS:
            raise ValueError("unsupported budget or allocation")
        if self.specialist in ("classifier", "novelty"):
            raise ValueError("invalid specialist")
        if self.specialist is None and self.fraction != 0:
            raise ValueError("allocation requires a specialist")
        for threshold in (self.classifier_threshold, self.specialist_threshold):
            if threshold is not None and not math.isfinite(threshold):
                raise ValueError("thresholds must be finite or None (disabled)")

    @property
    def identifier(self):
        return f"classifier+novelty={int(self.novelty)}+{self.specialist or 'none'}@{self.fraction:g}"


def parallel_gap_evidence(legacy, missing, legacy_threshold, missing_threshold):
    """OR independently thresholded gap branches without mixing their scales."""
    if legacy.score.shape != missing.score.shape:
        raise ValueError("parallel gaps require aligned evidence")
    triggers = np.zeros(len(legacy.score), bool)
    for component, threshold in (
        (legacy, legacy_threshold),
        (missing, missing_threshold),
    ):
        if threshold is not None:
            triggers |= component.supported & (component.score >= threshold)
    return Evidence(triggers.astype(float), legacy.supported | missing.supported)


def classifier_threshold(scores, allowance):
    """Conservative >= threshold; None disables a component without exposure."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all() or allowance < 0:
        raise ValueError("invalid threshold population or allowance")
    if not len(scores):
        return None
    if allowance >= len(scores):
        return float(scores.min())
    index = len(scores) - allowance - 1
    threshold = float(np.nextafter(np.partition(scores, index)[index], np.inf))
    return threshold if math.isfinite(threshold) else None


def apply_policy(evidence: dict[str, Evidence], policy: Policy):
    """Return the OR decision and independent reason flags; never use labels."""
    if not policy.feasible:
        raise ValueError(f"infeasible policy: {policy.reason}")
    classifier = evidence["classifier"]
    reasons = dict(classifier=np.zeros(len(classifier.score), dtype=bool))
    for name, threshold in (
        ("classifier", policy.classifier_threshold),
        (policy.specialist, policy.specialist_threshold),
    ):
        if name is None:
            continue
        component = evidence[name]
        if len(component.score) != len(classifier.score):
            raise ValueError("component row counts differ")
        reasons[name] = (
            component.supported & (component.score >= threshold)
            if threshold is not None
            else np.zeros(len(classifier.score), bool)
        )
    if policy.novelty:
        component = evidence["novelty"]
        if len(component.score) != len(classifier.score):
            raise ValueError("component row counts differ")
        reasons["novelty"] = component.supported & (component.score >= 0.5)
    return np.logical_or.reduce(list(reasons.values())), reasons


def fit_policy(
    evidence, normal, *, novelty=False, specialist=None, fraction=0.0, rate=PRIMARY_RATE
):
    """Allocate one integer normal-FP allowance. No attack labels enter fitting."""
    normal = np.asarray(normal, dtype=bool)
    if normal.shape != evidence["classifier"].score.shape or not normal.any():
        raise ValueError("verified-normal exposure required")
    count = int(normal.sum())
    allowed = math.floor(rate * count)
    parameters = dict(
        novelty=novelty,
        specialist=specialist,
        fraction=fraction,
        rate=rate,
        normal_frames=count,
        allowed_fp=allowed,
    )
    Policy(**parameters)  # Validate choices even when the population is infeasible.
    novel = np.zeros(len(normal), dtype=bool)
    if novelty:
        n = evidence["novelty"]
        novel = n.supported & (n.score >= 0.5)
    reserved = int((normal & novel).sum())
    if reserved > allowed:
        return Policy(
            **parameters, feasible=False, reason="novelty exceeds total allowance"
        )
    remaining = allowed - reserved
    specialist_allowance = math.floor(fraction * remaining)
    thresholds = {}
    for name, allowance in (
        ("classifier", remaining - specialist_allowance),
        (specialist, specialist_allowance),
    ):
        if name is None:
            continue
        component = evidence[name]
        if component.score.shape != normal.shape:
            raise ValueError("component row counts differ")
        if not (normal & component.supported).any():
            return Policy(
                **parameters,
                feasible=False,
                reason=f"no supported normal exposure: {name}",
            )
        thresholds[name] = classifier_threshold(
            component.score[normal & ~novel & component.supported], allowance
        )
    policy = Policy(
        **parameters,
        classifier_threshold=thresholds["classifier"],
        specialist_threshold=thresholds.get(specialist),
    )
    predicted, _ = apply_policy(evidence, policy)
    achieved = int((predicted & normal).sum())
    if achieved > allowed:
        raise RuntimeError("combined budget exceeded")
    return Policy(**(asdict(policy) | dict(achieved_fp=achieved)))


def decision_counts(predicted, labels, supported):
    """Unknowns retain coverage; unsupported positives remain recall misses."""
    positive, negative = labels == 1, labels == 0
    tp, fp = int((predicted & positive).sum()), int((predicted & negative).sum())
    return dict(
        tp=tp,
        fp=fp,
        positives=int(positive.sum()),
        negatives=int(negative.sum()),
        unknown=int((labels < 0).sum()),
        physical_rows=len(labels),
        supported_frames=int(supported.sum()),
        unsupported_positives=int((positive & ~supported).sum()),
        recall=tp / int(positive.sum()) if positive.any() else None,
        fpr=fp / int(negative.sum()) if negative.any() else None,
    )


def comparison(predicted, baseline, labels):
    return {
        f"{change}_{kind}": int((mask & (labels == label)).sum())
        for change, mask in (
            ("gained", predicted & ~baseline),
            ("lost", baseline & ~predicted),
        )
        for kind, label in (("tp", 1), ("fp", 0))
    }


def describe_policy(
    evidence,
    policy,
    labels,
    families,
    vehicles,
    recordings,
    normal,
    *,
    baseline=None,
    masks=None,
):
    """Report full populations and overlap at the actual combined thresholds."""
    predicted, reasons = apply_policy(evidence, policy)
    supported = evidence["classifier"].supported.copy()
    for name in reasons:
        supported |= evidence[name].supported

    def group(mask):
        result = decision_counts(predicted[mask], labels[mask], supported[mask])
        if baseline is not None:
            result.update(comparison(predicted[mask], baseline[mask], labels[mask]))
        return result

    if masks is None:
        masks = population_masks(families, vehicles, recordings)

    def breakdown(name):
        return {str(k): group(mask) for k, mask in masks[name].items()}

    by_family = breakdown("families")
    recalls = [
        r["recall"]
        for k, r in by_family.items()
        if k != "normal" and r["recall"] is not None
    ]
    contributions = {}
    for name, trigger in reasons.items():
        others = np.zeros(len(labels), bool)
        for other, value in reasons.items():
            if other != name:
                others |= value
        contributions[name] = dict(
            decision_counts(trigger, labels, evidence[name].supported),
            unique_tp=int((trigger & ~others & (labels == 1)).sum()),
            unique_fp=int((trigger & ~others & (labels == 0)).sum()),
            overlap_tp=int((trigger & others & (labels == 1)).sum()),
            overlap_fp=int((trigger & others & (labels == 0)).sum()),
        )
    return dict(
        policy=asdict(policy),
        identifier=policy.identifier,
        aggregate=group(np.ones(len(labels), bool)),
        non_dos=group(masks["non_dos"]),
        dos=group(masks["dos"]),
        normal=group(normal),
        attack_recording_negatives=group(~normal & (labels == 0)),
        family_macro_recall=float(np.mean(recalls)) if recalls else None,
        by_family=by_family,
        by_vehicle=breakdown("vehicles"),
        by_recording=breakdown("recordings"),
        contributions=contributions,
    )


def population_masks(families, vehicles, recordings):
    """Reuse categorical masks across candidate policies on large cohorts."""
    return dict(
        non_dos=families != "dos",
        dos=families == "dos",
        **{
            name: {k: values == k for k in sorted(set(values))}
            for name, values in (
                ("families", families),
                ("vehicles", vehicles),
                ("recordings", recordings),
            )
        },
    )


def ranking_report(evidence, labels, families, vehicles, recordings):
    """Rankings disclose detector support; OR decisions are not probabilities."""
    from graphids.metrics import frame_metrics

    masks = population_masks(families, vehicles, recordings)
    result = {}
    for name, component in evidence.items():

        def metrics(mask, component=component):
            supported = mask & component.supported
            return dict(
                frame_metrics(component.score[supported], labels[supported]),
                physical_rows=int(mask.sum()),
                supported_frames=int(supported.sum()),
                unsupported_positives=int(
                    (mask & ~component.supported & (labels == 1)).sum()
                ),
            )

        result[name] = dict(
            aggregate=metrics(np.ones(len(labels), bool)),
            non_dos=metrics(masks["non_dos"]),
            **{
                f"by_{singular}": {
                    str(k): metrics(mask) for k, mask in masks[group].items()
                }
                for group, singular in (
                    ("families", "family"),
                    ("vehicles", "vehicle"),
                    ("recordings", "recording"),
                )
            },
        )
    return result


def study(evidence, labels, families, vehicles, recordings, normal, *, rates=BUDGETS):
    """Reused-source development selection; does not certify generalization."""
    labels, families, vehicles, recordings, normal = map(
        np.asarray, (labels, families, vehicles, recordings, normal)
    )
    n = len(labels)
    if (
        any(v.shape != (n,) for v in (families, vehicles, recordings, normal))
        or not np.isin(labels, [-1, 0, 1]).all()
    ):
        raise ValueError("invalid aligned study metadata")
    if (
        any(e.score.shape != (n,) for e in evidence.values())
        or not evidence["classifier"].supported.all()
    ):
        raise ValueError("complete aligned classifier evidence required")
    if (
        (evidence["classifier"].score < 0) | (evidence["classifier"].score > 1)
    ).any() or (normal & (labels != 0)).any():
        raise ValueError("invalid classifier probabilities or normal labels")
    candidates, selected = [], {}
    masks = population_masks(families, vehicles, recordings)
    for rate in rates:
        baseline_policy = fit_policy(evidence, normal, rate=rate)
        baseline, _ = apply_policy(evidence, baseline_policy)
        baseline_dos = int((baseline & (labels == 1) & (families == "dos")).sum())
        choices = [(False, None, 0.0), (True, None, 0.0)]
        choices += [
            (True, name, f)
            for name in sorted(set(evidence) - {"classifier", "novelty"})
            for f in FRACTIONS
        ]
        rows = []
        for novelty, specialist, fraction in choices:
            policy = fit_policy(
                evidence,
                normal,
                novelty=novelty,
                specialist=specialist,
                fraction=fraction,
                rate=rate,
            )
            if not policy.feasible:
                rows.append(
                    dict(
                        identifier=policy.identifier,
                        policy=asdict(policy),
                        eligible=False,
                    )
                )
                continue
            row = describe_policy(
                evidence,
                policy,
                labels,
                families,
                vehicles,
                recordings,
                normal,
                baseline=baseline,
                masks=masks,
            )
            row["eligible"] = row["dos"]["tp"] >= baseline_dos
            rows.append(row)
        novelty_row = next(
            r
            for r in rows
            if r["policy"]["novelty"] and r["policy"]["specialist"] is None
        )
        for row in rows:
            row["meets_dos_floor"] = row["eligible"]
            row["eligible_for_independent_confirmation"] = bool(
                row["eligible"]
                and row["policy"]["specialist"] is not None
                and novelty_row["policy"]["feasible"]
                and row["non_dos"]["tp"] > novelty_row["non_dos"]["tp"]
            )
            if row["policy"]["specialist"] is not None:
                row["eligible"] = row["eligible_for_independent_confirmation"]
        eligible = [r for r in rows if r["eligible"]]
        winner = min(
            eligible,
            key=lambda r: (
                -r["non_dos"]["tp"],
                r["aggregate"]["fp"],
                1
                + int(r["policy"]["novelty"])
                + int(r["policy"]["specialist"] is not None),
                r["identifier"],
            ),
        )
        selected[str(rate)] = dict(
            identifier=winner["identifier"], policy=winner["policy"]
        )
        candidates.extend(rows)
    return dict(
        primary_rate=PRIMARY_RATE,
        selected=selected,
        candidates=candidates,
        interpretation="Reused source-selection diagnostics; no independent confirmation or operational error-rate guarantee.",
    )
