"""Explain dataset inclusion from configuration, manifests and reviewed metadata."""

import argparse
import json
from pathlib import Path

from graphids.data.dataset_audit import audit_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", type=Path)
    parser.add_argument("--system-sha256")
    parser.add_argument(
        "--review", nargs=2, action="append", default=[], metavar=("PATH", "SHA256")
    )
    parser.add_argument("--inventory", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    if (args.system is None) != (args.system_sha256 is None):
        parser.error("--system and --system-sha256 are required together")

    def entry(pair):
        return dict(path=str(Path(pair[0]).resolve()), sha256=pair[1])

    report = audit_datasets(
        args.config,
        args.raw_root,
        args.output,
        system=args.system,
        system_sha256=args.system_sha256,
        reviews=[entry(pair) for pair in args.review],
        inventory=entry(args.inventory) if args.inventory else None,
    )
    print(json.dumps(dict(status=report["status"], **report["counts"])))


if __name__ == "__main__":
    main()
