"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.profiles import (
    context_fields,
    context_scores,
    fit_context_profiles,
)

__all__ = ["context_fields", "fit_context_profiles", "context_scores"]
