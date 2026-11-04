"""Recheck source query provenance without changing manifests or opening targets.

Run inside a CPU Slurm allocation. Upstream correspondence verifies curator
labels and replay-interface origin, not independently trusted incident intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from graphids._fs import file_hash
from graphids.data.recordings import CANRecordingManifest
from scripts.can_multiattack_manifest import (
    Components,
    acquisition_overlap,
    repair_clock,
    repair_replay_clock,
)
from scripts.can_pilot_manifest import compare_log


def source_groups(manifest, provenance, review):
    """Reconstruct the reviewed source grouping; read metadata only."""
    records = {r.key: r for r in manifest.records if not r.role.startswith("target_")}
    proofs = [p for p in provenance["recordings"] if p["key"] in records]
    if {p["key"] for p in proofs} != set(records) or len(proofs) != len(records):
        raise ValueError("source provenance coverage differs from manifest")
    canonical = {p: group[0] for group in review["aliases"] for p in group}
    groups = Components()
    for pair in review["candidate_reuse"]:
        groups.union(*pair["paths"])
    for i, left in enumerate(proofs):
        for right in proofs[i + 1 :]:
            if acquisition_overlap(left, right):
                groups.union(canonical[left["path"]], canonical[right["path"]])
    roles, result = {}, {}
    for proof in proofs:
        rec = records[proof["key"]]
        session = "capture-group:" + groups.find(canonical[proof["path"]])
        if (
            rec.session != session
            or rec.role != proof["role"]
            or rec.vehicle != proof["vehicle"]
        ):
            raise ValueError(f"reviewed source identity/group differs: {rec.key}")
        if session in roles and roles[session] != rec.role:
            raise ValueError("source reuse group crosses roles")
        roles[session] = rec.role
        result[rec.key] = dict(session=session, role=rec.role, vehicle=rec.vehicle)
    return result


def pinned_path(item, relocated):
    """Allow explicit file relocation only when the pinned identity is unchanged."""
    replacement = relocated.get(item["url"], item)
    if any(
        replacement[k] != item[k]
        for k in ("url", "source", "commit", "repository", "sha256")
    ):
        raise ValueError("relocated upstream identity differs")
    path = Path(replacement["download"])
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"upstream source changed: {item['source']}")
    return path


def audit(manifest_path, review_root, upstream_index=None):
    manifest = CANRecordingManifest.load(manifest_path, verify_files=False)
    paths = [
        review_root / name
        for name in (
            "multiattack-provenance.json",
            "recording-review.json",
            "plan.json",
        )
    ]
    provenance, review, plan = [json.loads(p.read_text()) for p in paths]
    groups = source_groups(manifest, provenance, review)
    families = json.loads(manifest_path.read_text())["attack_families"]
    proofs = {p["key"]: p for p in provenance["recordings"]}
    relocated = (
        {p["url"]: p for p in json.loads(upstream_index.read_text())}
        if upstream_index
        else {}
    )
    recordings = {}
    for rec in manifest.records:
        # The filter precedes every recording/upstream file access.
        if rec.role not in ("train_query", "val_query"):
            continue
        proof = proofs[rec.key]
        assignment = plan["assignments"][proof["path"]]
        if (
            families[rec.key] != proof["attack_family"]
            or assignment["role"] != rec.role
        ):
            raise ValueError("reviewed family/assignment differs")
        if file_hash(Path(rec.path)) != rec.sha256:
            raise ValueError(f"source recording changed: {rec.key}")
        upstream = [
            dict(item, download=str(pinned_path(item, relocated)))
            for item in proof["upstream"]
        ]
        log = next(p for p in upstream if p["source"].endswith(".log"))
        if log["source"] != assignment["source_log"]:
            raise ValueError("upstream log identity differs")
        if rec.verified_normal:
            if families[rec.key] != "normal":
                raise ValueError("normal provenance/family differs")
            original = Path(rec.path)
        else:
            labels = next(p for p in upstream if p["source"].endswith(".csv"))
            if labels["source"] != assignment["source_labels"]:
                raise ValueError("upstream label identity differs")
            original = Path(labels["download"])
        interface_labels = assignment.get("verify_replay_interface_labels", False)
        match = compare_log(
            original, Path(log["download"]), interface_labels=interface_labels
        )
        if match["rows"] != proof["rows"]:
            raise ValueError("upstream row count differs")
        repair = proof.get("clock_repair")
        if repair:
            if file_hash(original) != repair["raw_sha256"]:
                raise ValueError("original clock-repair source differs")
            if file_hash(Path(repair["audit"])) != repair["audit_sha256"]:
                raise ValueError("saved clock-repair audit differs")
            # Reproduce into local scratch; never overwrite reviewed artifacts.
            with tempfile.TemporaryDirectory() as scratch:
                output = Path(scratch) / "reproduced.csv"
                reproduced = (
                    repair_replay_clock(original, Path(log["download"]), output)
                    if assignment.get("source_log_repo") == "can-ml"
                    else repair_clock(original, output)
                )
                if reproduced["derived_sha256"] != rec.sha256 or any(
                    reproduced[k] != repair[k]
                    for k in (
                        "audit_sha256",
                        "changed_rows",
                        "maximum_correction_seconds",
                    )
                ):
                    raise ValueError("clock repair does not reproduce exactly")
        elif file_hash(original) != rec.sha256:
            raise ValueError("unrepaired curator/source content differs")
        recordings[rec.key] = dict(
            **groups[rec.key],
            family=families[rec.key],
            sha256=rec.sha256,
            correspondence=match,
            clock_repair=repair,
            upstream=[
                dict(source=p["source"], commit=p["commit"], sha256=p["sha256"])
                for p in upstream
            ],
        )
        print(
            f"verified upstream labels/frames and clock repair: {rec.key}", flush=True
        )
    return dict(
        status="complete",
        created_at=datetime.now(UTC).isoformat(),
        manifest_sha256=file_hash(manifest_path),
        review_sha256={str(p): file_hash(p) for p in paths},
        relocated_upstream_index_sha256=file_hash(upstream_index)
        if upstream_index
        else None,
        source_groups=groups,
        query_recordings=recordings,
        independent_ground_truth_audit="unavailable: no separately trusted incident intervals",
        independent_confirmation=[],
        independent_calibration=[],
        interpretation=(
            "Curator content and replay-interface labels reverified against pinned "
            "upstream logs; reviewed grouping reconstructed. Sampled reuse checks "
            "do not prove absence of all partial reuse or independent driving trips. "
            "Existing validation remains selection data. Reference roles unchanged."
        ),
        target_files_opened=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--upstream-index",
        type=Path,
        help="Explicit relocated pinned downloads; hashes and source identity must match",
    )
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "run source provenance analysis inside a CPU Slurm allocation"
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.manifest, args.review_root, args.upstream_index)
    result["script_sha256"] = file_hash(Path(__file__))
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
