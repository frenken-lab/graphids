"""One fixed normal-trained adjacent-byte hypothesis on frozen source traffic.

Compare temporal bytes and adjacent-byte context at zero added normal FP. No
neural fitting/inference, target access, threshold grid or policy promotion."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.workflows.studies import (
    context_report as context_report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "run source context fitting/scoring inside a Slurm allocation"
        )
    result = context_report(args.report, args.output, report_sha256=args.report_sha256)
    print(
        json.dumps(dict(status=result["status"], source_frames=result["source_frames"]))
    )


if __name__ == "__main__":
    main()
