"""Compare independent detector evidence on reused source validation in CPU Slurm.

No training, target scoring, or automatic promotion. Writes only a new directory."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.workflows.studies import (
    detection_report as detection_report,
)
from graphids.detection.workflows.studies import (
    selected_suite as selected_suite,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument(
        "--comparator", action="append", default=[], metavar="NAME=SUITE"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run the source comparison inside a CPU Slurm allocation")
    comparators = {}
    for value in args.comparator:
        name, root = value.split("=", 1)
        if name in comparators:
            raise ValueError("duplicate comparator")
        comparators[name] = Path(root).resolve()
    report = detection_report(
        args.suite.resolve(), args.output.resolve(), comparators=comparators
    )
    print(json.dumps(dict(status=report["status"], system=report["system"])))


if __name__ == "__main__":
    main()
