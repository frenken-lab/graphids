"""Method names for source studies and the locked assessment CLI."""

from enum import StrEnum


class SourceMethod(StrEnum):
    histogram = "histogram"
    gru = "gru"
    graph_mamba = "graph_mamba"
    graph_mamba_no_graph = "graph_mamba_no_graph"


class AssessmentMethod(StrEnum):
    """The original assessment protocol excludes source-only graph controls."""

    histogram = "histogram"
    gru = "gru"
    graph_mamba = "graph_mamba"
