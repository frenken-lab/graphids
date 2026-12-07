"""Compare frozen source policies under family and recording TP retention.

Reads hash-bound reports only. Does not open traffic, fit or export a policy."""

import argparse
from pathlib import Path

from graphids.detection.workflows.reports import (
    retention_analysis as retention_analysis,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--refinement-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.refinement is None) != (args.refinement_sha256 is None):
        parser.error("--refinement and --refinement-sha256 must be provided together")
    retention_analysis(
        dict(path=str(args.report.resolve()), sha256=args.report_sha256),
        args.output,
        refinement=dict(
            path=str(args.refinement.resolve()), sha256=args.refinement_sha256
        )
        if args.refinement is not None
        else None,
    )


if __name__ == "__main__":
    main()
