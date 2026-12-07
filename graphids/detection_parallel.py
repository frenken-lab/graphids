"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.profiles import (
    CANID,
    ParallelGapSpec,
    ParallelGapStream,
    Threshold,
    calibrate_additive,
    calibrate_parallel,
    load_parallel,
    score_parallel,
    validate_additive,
)

__all__ = [
    "CANID",
    "Threshold",
    "ParallelGapSpec",
    "load_parallel",
    "ParallelGapStream",
    "score_parallel",
    "calibrate_parallel",
    "validate_additive",
    "calibrate_additive",
]
