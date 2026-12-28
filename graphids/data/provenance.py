"""Pinned remote byte identities and conservative provenance projections.

Metadata and byte-identity checks never approve calibration or evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from graphids._fs import atomic_write_json, file_hash
from graphids.artifacts import link
from graphids.data.inventory import PENDING, audit_inventory

MAX_FILE_BYTES = 256 * 1024**2


def stream_identity(stream, *, clock=False, max_bytes=MAX_FILE_BYTES):
    """Hash exact bytes; optionally inspect only log timestamps/interfaces."""
    digest = hashlib.sha256()
    total = rows = backsteps = 0
    first = last = None
    interfaces = set()
    pending = b""

    def inspect(line):
        nonlocal rows, backsteps, first, last
        parts = line.split(maxsplit=2)
        if (
            len(parts) != 3
            or not parts[0].startswith(b"(")
            or not parts[0].endswith(b")")
        ):
            raise ValueError("invalid candump timestamp/interface row")
        timestamp = float(parts[0][1:-1])
        if not math.isfinite(timestamp):
            raise ValueError("nonfinite recording clock")
        backsteps += last is not None and timestamp < last
        first = timestamp if first is None else first
        last = timestamp
        interfaces.add(parts[1].decode("ascii"))
        rows += 1

    while chunk := stream.read(1024 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("upstream file exceeds frozen review byte limit")
        digest.update(chunk)
        if clock:
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()
            if len(pending) > 4096:
                raise ValueError("unexpectedly long candump row")
            for line in lines:
                inspect(line)
    if not total:
        raise ValueError("empty upstream file")
    result = dict(sha256=digest.hexdigest(), bytes=total)
    if clock:
        if pending:
            inspect(pending)
        result.update(
            rows=rows,
            first_timestamp=first,
            last_timestamp=last,
            decreasing_clock_rows=backsteps,
            span_seconds=last - first,
            interfaces=sorted(interfaces),
        )
    return result


def pinned_url(entry):
    """Reject mutable references and URLs outside the explicit source contract."""
    commit = entry["commit"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("upstream source requires a full commit identity")
    source = entry["source"]
    if source.startswith("/") or ".." in Path(source).parts:
        raise ValueError("invalid upstream source path")
    expected = (
        "https://api.bitbucket.org/2.0/repositories/brooke-lampe/"
        f"{entry['repository']}/src/{commit}/" + urllib.parse.quote(source, safe="/")
    )
    if entry["url"] != expected:
        raise ValueError("source URL differs from its pinned repository/path")
    return expected


def fetch_identity(task):
    kind, entry = task
    url = pinned_url(entry)
    record = dict(kind=kind, **entry)
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "GraphIDS outcome-blind provenance review"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.headers.get_content_type() in ("text/html", "application/json"):
                raise ValueError("expected a pinned traffic file, received HTML/JSON")
            identity = stream_identity(response, clock=kind == "normal_log")
        if "expected_bytes" in entry and identity["bytes"] != entry["expected_bytes"]:
            raise ValueError("upstream byte count differs from pinned listing")
        record.update(status="verified_remote_identity", identity=identity)
        if "expected_sha256" in entry:
            record["exact_local_hash_match"] = (
                identity["sha256"] == entry["expected_sha256"]
            )
            if not record["exact_local_hash_match"]:
                record["status"] = "upstream_local_hash_mismatch"
    except (OSError, ValueError, urllib.error.URLError) as exc:
        record.update(status="review_unresolved", error=str(exc))
    return record


def resolved_identities(records, checks):
    """Correct aliases only after exact pinned bytes establish vehicle identity."""
    by_path = {r["path"]: r for r in records}
    resolved = []
    seen = set()
    for check in checks:
        path = check["local"]
        if path in seen:
            raise ValueError("duplicate local identity check")
        seen.add(path)
        record = by_path[path]
        verified = (
            check["status"] == "verified_remote_identity"
            and check.get("exact_local_hash_match") is True
            and check["identity"]["sha256"] == record["sha256"]
            and check["source"].split("/", 1)[0] == check["claimed_vehicle"]
            and check["claimed_vehicle"] in record["vehicle_candidates"]
            and set(check["aliases"]) == set(record["aliases"])
        )
        resolved.append(
            dict(
                path=path,
                aliases=record["aliases"],
                prior_vehicle_candidates=record["vehicle_candidates"],
                vehicle=check["claimed_vehicle"] if verified else None,
                identity_resolved=verified,
                upstream_url=check["url"],
                sha256=record["sha256"],
                approved_for_evaluation=False,
                remaining_requirements=[
                    "original acquisition and replay-base lineage",
                    "historical inspection/use disclosure",
                    "group-level ingestion review",
                ],
            )
        )
    return resolved


def summarize_history(history):
    """Keep evidence of prior evaluation separate from file-level attribution."""
    rows = []
    for database in history["databases"]:
        if not database["unchanged"]:
            raise ValueError("historical database changed during inspection")
        runs = [r for r in database["runs"] if r["evaluation_metric_keys"]]
        rows.append(
            dict(
                database=database["path"],
                evaluation_runs=len(runs),
                by_experiment=dict(Counter(r["experiment"] for r in runs)),
                run_ids=[r["run_uuid"] for r in runs],
            )
        )
    return dict(
        databases=rows,
        interpretation="Prior evaluation activity is established. Dataset-level metric names alone do not identify every file actually scored; missing file-level attribution does not certify untouched data.",
    )


def identity_corrected_inventory(readiness, corrections):
    """Recompute group exclusions without erasing prior use or old identities."""
    verified = {r["path"]: r for r in corrections if r["identity_resolved"]}
    records = []
    for original in readiness["records"]:
        row = dict(original)
        if correction := verified.get(row["path"]):
            row["pre_review_status"] = row["status"]
            row["pre_review_vehicle_candidates"] = row["vehicle_candidates"]
            row["vehicle"] = correction["vehicle"]
            row["vehicle_candidates"] = [correction["vehicle"]]
            row["identity_evidence_url"] = correction["upstream_url"]
            if row["status"] == "excluded_pending_vehicle_identity_review":
                row["status"] = PENDING
        records.append(row)
    result = audit_inventory(
        dict(
            records=records,
            counts=dict(
                canonical_recordings=len(records),
                by_status=dict(Counter(r["status"] for r in records)),
            ),
        )
    )
    result["status"] = (
        "identity_corrected_projection_acquisition_and_inspection_unresolved"
    )
    result["basis"] = (
        "December 2 inventory plus December 4 exact pinned-label SHA256 matches. "
        "Earlier historical statuses are retained in pre_review fields. "
        "Legacy dataset-level test activity still needs file-level attribution."
    )
    return result


def review(plan_path, readiness_path, history_path, output, *, runner):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run provenance review in a CPU Slurm allocation")
    if output.exists():
        raise FileExistsError("provenance review requires a new output directory")
    plan = json.loads(plan_path.read_text())
    if file_hash(readiness_path) != plan["readiness_sha256"]:
        raise ValueError("review roster no longer matches its frozen inventory")
    if plan["policy"]["approved_roster"] or not plan["policy"]["outcome_blind"]:
        raise ValueError("this plan must be outcome-blind and provenance-only")
    tasks = [("normal_log", r) for r in plan["normal_log_review"]]
    tasks += [("label_identity", r) for r in plan["conflicted_label_identity_review"]]
    # Validate all URLs before any network read.
    for _, entry in tasks:
        pinned_url(entry)
    output.mkdir(parents=True)
    checks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch_identity, tasks):
            checks.append(result)
            atomic_write_json(
                output / "remote-identities.json", checks, allow_nan=False
            )
            print(f"{result['status']}: {result['source']}", flush=True)
    readiness = json.loads(readiness_path.read_text())
    identity = resolved_identities(
        readiness["records"], [r for r in checks if r["kind"] == "label_identity"]
    )
    atomic_write_json(
        output / "identity-corrected-inventory.json",
        identity_corrected_inventory(readiness, identity),
        allow_nan=False,
    )
    normals = [r for r in checks if r["kind"] == "normal_log"]
    report = dict(
        schema_version=1,
        status="provenance_review_complete_roster_unapproved",
        created_at=datetime.now(UTC).isoformat(),
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        inputs={
            str(p): file_hash(p) for p in (plan_path, readiness_path, history_path)
        },
        script_sha256=file_hash(runner),
        implementation={
            name: link(Path(__file__).with_name(name))
            for name in ("provenance.py", "inventory.py")
        },
        identity_corrections=identity,
        normal_logs=normals,
        historical_inspection=summarize_history(json.loads(history_path.read_text())),
        counts=dict(
            remote_files=len(checks),
            remote_verified=sum(
                r["status"] == "verified_remote_identity" for r in checks
            ),
            identity_conflicts_resolved=sum(r["identity_resolved"] for r in identity),
            upstream_normal_logs=len(normals),
            upstream_only_normal_leads=sum(
                r["curated_record"] is None for r in normals
            ),
            approved_evaluation_recordings=0,
        ),
        approved_roster=[],
        ready_for_evaluation=False,
        limits=[
            "Exact identity and publisher metadata do not establish independent driving acquisitions.",
            "Normal-log clocks and hashes are provenance QC, not full payload/label ingestion verification.",
            "Upstream-only normal leads may be replay bases or previously inspected; prior use must be resolved.",
            "Original publication evidence and historical dispositions are retained unchanged.",
            "No local candidate traffic, numeric model outcomes, prediction arrays, fitted normalizers or checkpoints were opened.",
        ],
    )
    atomic_write_json(output / "review.json", report, allow_nan=False)
    print(json.dumps(report["counts"], indent=2), flush=True)
    return report
