"""Source-only Pareto frontiers and frozen-score error attribution in CPU Slurm.

Writes a new directory. Does not fit, promote policies, or open target traffic."""

import argparse
import json
import os
from pathlib import Path

from graphids.detection.analysis import TradeoffConstraints
from graphids.detection.workflows.reports import (
    diagnostics as diagnostics,
)
from graphids.detection.workflows.reports import (
    plot_frontier as plot_frontier,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--max-fp-increase", type=float)
    parser.add_argument("--max-dos-tp-loss", type=int, default=0)
    parser.add_argument("--near-attack-seconds", type=float, default=0.1)
    parser.add_argument("--examples-per-category", type=int, default=3)
    parser.add_argument("--frontier-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source diagnostics inside a CPU Slurm allocation")
    if args.max_fp_increase is None and args.max_dos_tp_loss:
        parser.error("--max-dos-tp-loss requires an explicit --max-fp-increase")
    constraints = (
        TradeoffConstraints(
            max_fp_increase=args.max_fp_increase, max_dos_tp_loss=args.max_dos_tp_loss
        )
        if args.max_fp_increase is not None
        else None
    )
    report = diagnostics(
        args.report.resolve(),
        args.output.resolve(),
        candidate=args.candidate,
        constraints=constraints,
        near_attack_seconds=args.near_attack_seconds,
        examples_per_category=args.examples_per_category,
        frontier_only=args.frontier_only,
        plot=args.plot,
        report_sha256=args.report_sha256,
    )
    print(
        json.dumps(
            dict(
                status=report["status"],
                output=str(args.output),
                recommendation=report["frontier"]["recommendation"],
            )
        )
    )


if __name__ == "__main__":
    main()
