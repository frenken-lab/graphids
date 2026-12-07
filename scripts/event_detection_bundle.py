"""Verify and export a frozen parallel-gap research candidate inside Slurm.

Replays source statistical evidence and bounded classifier prefixes. Export is
for review and approved assessment; it does not promote or independently validate
the candidate and does not fit any thresholds or profiles."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.workflows.bundle import (
    export_bundle as export_bundle,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--refinement-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-events", type=int, default=16384)
    parser.add_argument("--prefix-frames", type=int, default=128)
    parser.add_argument("--additive-report", type=Path)
    parser.add_argument("--additive-sha256")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source bundle verification inside a Slurm allocation")
    result = export_bundle(
        args.refinement.resolve(),
        args.output.resolve(),
        refinement_sha256=args.refinement_sha256,
        device=args.device,
        chunk_events=args.chunk_events,
        prefix_frames=args.prefix_frames,
        additive_path=args.additive_report,
        additive_sha256=args.additive_sha256,
    )
    print(json.dumps(dict(status=result["status"], system=result["system"])))


if __name__ == "__main__":
    main()
