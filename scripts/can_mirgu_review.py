"""Review all predeclared original CAN-MIRGU captures without model scoring."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from graphids._fs import atomic_write_json
from graphids.artifacts import link, verify_link
from graphids.data.mirgu import inspect_metadata, write_capture


def review_capture(download, output):
    """Verify downloaded bytes and publish one complete canonical capture."""
    source = download["source"]
    raw = verify_link(download["artifact"])
    before = raw.stat()
    if before.st_size != source["bytes"]:
        raise ValueError("predeclared raw capture size differs")
    destination = output / "canonical" / Path(source["path"]).with_suffix(".csv")
    normal = source["path"].startswith("CAN-MIRGU/Benign/")
    with raw.open("rb") as handle:
        receipt = write_capture(handle, destination, verified_normal=normal)
    after = raw.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("raw capture changed during ingestion")
    receipt.update(
        publisher_path=source["path"],
        publisher_identity=source["identity"],
        modality="normal" if normal else "injection",
        raw=download["artifact"],
        canonical=link(destination),
        approved=False,
    )
    return receipt


def review(plan_path, download_path, output, workers):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run whole-corpus ingestion inside a CPU Slurm allocation")
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(plan_path.read_text())
    downloads = json.loads(download_path.read_text())
    if (
        downloads["status"] != "complete"
        or downloads["plan_sha256"] != link(plan_path)["sha256"]
        or downloads["target_predictions"] != 0
        or len(downloads["records"]) != len(plan["files"])
        or {r["source"]["identity"] for r in downloads["records"]}
        != {r["identity"] for r in plan["files"]}
    ):
        raise ValueError("complete hash-bound predeclared download coverage required")
    declared = {r["identity"]: r for r in plan["files"]}
    if any(
        r["source"] != declared[r["source"]["identity"]] for r in downloads["records"]
    ):
        raise ValueError("download source declarations differ from frozen plan")
    metadata = inspect_metadata(verify_link(plan["publisher_metadata"]).read_bytes())
    atomic_write_json(output / "publisher-metadata-audit.json", metadata)
    result = dict(
        status="running_format_review_only",
        plan=link(plan_path),
        downloads=link(download_path),
        implementation=link(__file__),
        parser=link(Path(__file__).resolve().parents[1] / "graphids/data/mirgu.py"),
        records=[],
        errors=[],
        target_predictions=0,
        approved_recordings=0,
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        pending = {
            executor.submit(review_capture, row, output): row
            for row in downloads["records"]
        }
        for future in as_completed(pending):
            row = pending[future]
            try:
                receipt = future.result()
            except Exception as error:
                result["errors"].append(
                    dict(publisher_path=row["source"]["path"], error=repr(error))
                )
                print("Rejected", row["source"]["path"], repr(error), flush=True)
            else:
                result["records"].append(receipt)
                print(
                    "Reviewed", receipt["publisher_path"], receipt["frames"], flush=True
                )
            atomic_write_json(output / "review.json", result)
    rows = sorted(result["records"], key=lambda row: row["publisher_path"])
    pairs = []
    for i, first in enumerate(rows):
        for second in rows[i + 1 :]:
            start = max(first["first_time_us"], second["first_time_us"])
            end = min(first["last_time_us"], second["last_time_us"])
            same_physical = (
                first["physical_sequence_sha256"] == second["physical_sequence_sha256"]
            )
            same_content = (
                first["content_sequence_sha256"] == second["content_sequence_sha256"]
            )
            if start <= end or same_physical or same_content:
                pairs.append(
                    dict(
                        first=first["publisher_path"],
                        second=second["publisher_path"],
                        clock_span_overlap_us=max(0, end - start),
                        identical_physical_sequence=same_physical,
                        identical_content_sequence=same_content,
                    )
                )
    result.update(
        status="complete_format_review_only"
        if not result["errors"]
        else "incomplete_format_review_only",
        records=rows,
        reviewed_frames=sum(row["frames"] for row in rows),
        positive_labels=sum(row["positive_labels"] for row in rows),
        canonical_bytes=sum(
            Path(row["canonical"]["path"]).stat().st_size for row in rows
        ),
        temporal_or_whole_sequence_links=pairs,
        relationship_limit="Clock spans and whole-sequence hashes neither rule out partial replay nor establish independent sessions. No acquisition approval or target role assignment follows.",
    )
    atomic_write_json(output / "review.json", result)
    if result["errors"]:
        raise ValueError("one or more original captures failed strict ingestion")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    result = review(args.plan, args.downloads, args.output, args.workers)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("records", "temporal_or_whole_sequence_links")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
