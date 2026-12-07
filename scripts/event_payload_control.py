"""Sparse vehicle/ID/byte-position normal-payload controls, with frozen counts.

Run via scripts.event_causal_controls --payload-transition. Both models predict
each current byte before observing its value; evaluation scores the observation.
"""

# Historical import surface; numerical behavior lives in the library.
from graphids.detection_profiles import (
    BLOCK,
    MARGINAL_MASS,
    TABLES,
    TRANSITION_MASS,
    _table,
    _totals,
    byte_probabilities,
    fit_payload_profiles,
    lookup,
    payload_scores,
    save_profiles,
)

__all__ = [
    "BLOCK",
    "MARGINAL_MASS",
    "TRANSITION_MASS",
    "TABLES",
    "_table",
    "_totals",
    "lookup",
    "fit_payload_profiles",
    "byte_probabilities",
    "payload_scores",
    "save_profiles",
]
