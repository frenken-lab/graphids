"""One fixed normal-only payload normalization comparison on reused source data."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.workflows.studies import (
    calibration_report as calibration_report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-report", type=Path, required=True)
    parser.add_argument("--context-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run calibration comparison in a CPU Slurm allocation")
    result = calibration_report(
        args.context_report, args.output, report_sha256=args.context_report_sha256
    )
    print(
        json.dumps(dict(status=result["status"], source_frames=result["source_frames"]))
    )


if __name__ == "__main__":
    main()
