"""Review historical inputs inside Slurm without opening model outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphids.data.inspection import review_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = review_inputs(
        args.inventory,
        args.cache_root,
        args.database,
        args.output,
        runner=Path(__file__),
    )
    print(
        json.dumps(
            dict(counts=report["counts"], evaluation_runs=report["evaluation_runs"])
        )
    )


if __name__ == "__main__":
    main()
