"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.assessment import (
    AssessmentRecording,
    AssessmentRoster,
    assessment,
    load_models,
    roster_readiness,
    score_models,
    verify_system,
)

__all__ = [
    "AssessmentRecording",
    "AssessmentRoster",
    "assessment",
    "load_models",
    "roster_readiness",
    "score_models",
    "verify_system",
]
