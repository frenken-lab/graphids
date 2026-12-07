"""Compatibility imports; implementation lives in graphids.detection."""

from graphids.detection.artifacts import (
    Artifact,
    flatten,
    link,
    load_normal_profiles,
    read_evidence,
    read_saved_evidence,
    save_decisions,
    save_evidence,
    save_normal_profiles,
    source_recording_rows,
    statistical_evidence,
    verify_link,
    write_json,
)

__all__ = [
    "Artifact",
    "flatten",
    "link",
    "load_normal_profiles",
    "read_evidence",
    "read_saved_evidence",
    "save_decisions",
    "save_evidence",
    "save_normal_profiles",
    "source_recording_rows",
    "statistical_evidence",
    "verify_link",
    "write_json",
]
