"""Review pinned provenance inside Slurm without fitting or model outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

from graphids.data.provenance import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    review(args.plan, args.readiness, args.history, args.output, runner=Path(__file__))


if __name__ == "__main__":
    main()
