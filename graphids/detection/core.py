"""Detector evidence, policy fitting and frame decisions."""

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
