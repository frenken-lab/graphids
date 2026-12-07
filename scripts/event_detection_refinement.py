"""Audit and refine gap specialists on saved source evidence inside CPU Slurm.

Fixed experiment: extend missing timing support, and require byte corroboration
for early gaps. Fits statistical profiles on normal training and zero-FP gap
thresholds on normal validation. No neural fitting or system promotion."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.workflows.studies import (
    refinement_report as refinement_report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-refinement", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source refinement inside a CPU Slurm allocation")
    result = refinement_report(
        args.report.resolve(),
        args.output.resolve(),
        report_sha256=args.report_sha256,
        prior_refinement=args.prior_refinement.resolve()
        if args.prior_refinement
        else None,
    )
    print(json.dumps(dict(status=result["status"], output=str(args.output))))


if __name__ == "__main__":
    main()
