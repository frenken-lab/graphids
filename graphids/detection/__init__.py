"""Public detector API; historical imports remain supported."""

from graphids.detection.core import (
    BUDGETS,
    FRACTIONS,
    PRIMARY_RATE,
    Evidence,
    Policy,
    apply_policy,
    classifier_threshold,
    fit_policy,
    parallel_gap_evidence,
)

__all__ = [
    "BUDGETS",
    "Evidence",
    "FRACTIONS",
    "PRIMARY_RATE",
    "Policy",
    "apply_policy",
    "classifier_threshold",
    "fit_policy",
    "parallel_gap_evidence",
]

from graphids.detection.analysis import (
    comparison,
    decision_counts,
    describe_policy,
    population_masks,
    ranking_report,
    study,
)

__all__ += [
    "comparison",
    "decision_counts",
    "describe_policy",
    "population_masks",
    "ranking_report",
    "study",
]
