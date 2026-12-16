"""Losslessly pack complete schema-1 event epochs; optionally remove verified shards.

python scripts/maintenance/pack_event_scores.py EPOCH_DIRECTORY --remove-shards
Metrics and physical rows are preserved. An index is replaced only after the
new packed file's SHA256 agrees with the canonical source rows. Incomplete
epochs without an index are deliberately excluded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphids.evaluation import pack_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--remove-shards", action="store_true")
    args = parser.parse_args()
    for directory in args.directories:
        print(
            json.dumps(pack_epoch(directory, remove_shards=args.remove_shards)),
            flush=True,
        )


if __name__ == "__main__":
    main()
