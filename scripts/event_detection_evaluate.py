"""Prepare, calibrate or evaluate a frozen detector system inside Slurm.

Preparation checks approved metadata without opening candidate traffic.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "calibrate", "evaluate"))
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--system-sha256", required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument(
        "--phase", choices=("calibration", "evaluation"), default="evaluation"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-events", type=int, default=16384)
    args = parser.parse_args()
    if args.command != "prepare" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run calibration/evaluation inside a Slurm allocation")
    if args.command != "prepare" and args.cache_root is None:
        parser.error("--cache-root required for calibration/evaluation")
    from graphids.detection.assessment import assessment

    report = assessment(
        args.system.resolve(),
        args.system_sha256,
        args.roster.resolve(),
        args.output.resolve(),
        phase=args.phase
        if args.command == "prepare"
        else ("calibration" if args.command == "calibrate" else "evaluation"),
        cache_root=args.cache_root,
        device=args.device,
        chunk_events=args.chunk_events,
        prepare=args.command == "prepare",
    )
    print(
        json.dumps(
            {k: report[k] for k in ("status", "phase")}
            | dict(requirements=report.get("requirements", []))
        )
    )


if __name__ == "__main__":
    main()
