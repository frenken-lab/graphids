"""Replay the original selected detector plus the frozen missing-ID gap branch.

One fixed, source-only composition inside CPU Slurm. No fitting, threshold search,
neural inference, system export or policy promotion."""

import argparse
from pathlib import Path

from graphids.detection.source import verify_counts as verify_counts
from graphids.detection.workflows.studies import (
    additive_report as additive_report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--refinement-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-events", type=int, default=16384)
    args = parser.parse_args()
    additive_report(
        args.refinement,
        args.output,
        refinement_sha256=args.refinement_sha256,
        chunk_events=args.chunk_events,
    )


if __name__ == "__main__":
    main()
