"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.analysis import (
    TradeoffConstraints,
    attribute_recording,
    audit_timing_support,
    corroborate_early_gap,
    nearest_attack_distance,
    pareto_frontier,
    retention_report,
    tradeoff_report,
)

__all__ = [
    "corroborate_early_gap",
    "audit_timing_support",
    "TradeoffConstraints",
    "pareto_frontier",
    "tradeoff_report",
    "retention_report",
    "nearest_attack_distance",
    "attribute_recording",
]
