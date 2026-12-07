"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.profiles import (
    ARMS,
    MIN_CALIBRATION,
    MIN_TRAIN,
    SCALE_FLOOR,
    fit_normalization,
    normalize_scores,
    qualify_normalization,
    strata,
    trusted,
)

__all__ = [
    "MIN_TRAIN",
    "MIN_CALIBRATION",
    "SCALE_FLOOR",
    "ARMS",
    "strata",
    "trusted",
    "fit_normalization",
    "qualify_normalization",
    "normalize_scores",
]
