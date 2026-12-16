"""CTAT upstream correspondence, explicit clock repairs and source grouping."""

from __future__ import annotations

import csv
import json
import tempfile
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from graphids._fs import file_hash
from graphids.data.recordings import CANRecordingManifest


def compare_log(local, source, *, interface_labels=False):
    """Verify the complete timed-frame multiset under documented curation.

    Upstream label.py sorts clocks, including ties. Record original backsteps
    and ordering changes explicitly; never change local recording order. Times
    are compared at candump's six-decimal seconds precision.
    """
    with local.open(newline="") as raw, source.open() as original:
        first = original.readline().split()[0]
        origin = float(first.strip("()"))
        original.seek(0)
        reader = csv.DictReader(raw)
        first_local = next(reader)
        local_origin = float(first_local["timestamp"])
        raw.seek(0)
        local_frames = Counter(
            (
                round(float(row["timestamp"]), 6),
                row["arbitration_id"],
                row["data_field"],
            )
            + ((int(row["attack"]),) if interface_labels else ())
            for row in csv.DictReader(raw)
        )
        rows = sum(local_frames.values())
        offset = origin - local_origin
        end = last = origin
        backsteps = 0
        largest_backstep = 0.0
        original_count = 0
        interfaces = set()
        for line in original:
            timestamp, _interface, frame = line.split()
            interfaces.add(_interface)
            timestamp = float(timestamp.strip("()"))
            arb, payload = frame.split("#")
            key = (round(timestamp - offset, 6), arb, payload)
            if interface_labels:
                key += (int(_interface in {"vcan1", "vcan3", "vcan5", "vcan7"}),)
            if not local_frames[key]:
                raise ValueError(
                    f"timed frame differs at original row {original_count + 1}: {local}"
                )
            local_frames[key] -= 1
            if not local_frames[key]:
                del local_frames[key]
            backsteps += timestamp < last
            largest_backstep = max(largest_backstep, last - timestamp)
            last = timestamp
            end = max(end, timestamp)
            original_count += 1
        if local_frames or original_count != rows:
            raise ValueError(f"row count differs: {local}")
    return {
        "rows": rows,
        "interfaces": sorted(interfaces),
        "acquisition_start": origin,
        "acquisition_end": end,
        "original_decreasing_clock_rows": backsteps,
        "original_largest_backstep_seconds": largest_backstep,
        "correspondence": "complete timed-frame multiset at 1 microsecond precision",
        "labels_from_replay_interfaces_verified": interface_labels,
        "ordering_provenance": (
            "can-ml convert_advanced.py preserves replay log order; local order preserved"
            if interface_labels
            else "curator label.py sorts timestamps; local order preserved"
        ),
    }


def repair_clock(source, destination, bound=Decimal("0.001")):
    """Prefix-max time only; preserve frame order and all other field values."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    audit = destination.with_suffix(".clock.jsonl")
    maximum = Decimal("-Infinity")
    changed, largest = 0, Decimal(0)
    try:
        with (
            source.open(newline="") as inp,
            destination.open("w", newline="") as out,
            audit.open("w") as log,
        ):
            reader = csv.DictReader(inp)
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for index, row in enumerate(reader, 2):
                original = Decimal(row["timestamp"])
                if not original.is_finite():
                    raise ValueError("nonfinite clock")
                effective = max(maximum, original)
                delta = effective - original
                if delta > bound:
                    raise ValueError(
                        f"clock correction exceeds {bound}s at row {index}: {source}"
                    )
                if delta:
                    changed += 1
                    largest = max(largest, delta)
                    log.write(
                        json.dumps(
                            dict(
                                csv_line=index,
                                original=row["timestamp"],
                                effective=str(effective),
                                delta_seconds=str(delta),
                            )
                        )
                        + "\n"
                    )
                    row["timestamp"] = str(effective)
                maximum = effective
                writer.writerow(row)
    except Exception:
        destination.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        raise
    return dict(
        method="prefix maximum; no row reordering",
        changed_rows=changed,
        maximum_correction_seconds=str(largest),
        bound_seconds=str(bound),
        raw_sha256=file_hash(source),
        derived_sha256=file_hash(destination),
        audit=str(audit),
        audit_sha256=file_hash(audit),
    )


def repair_replay_clock(source, log_path, destination, bound=Decimal("0.001")):
    """Verify row/interface alignment, repair each stream, then stably merge.

    Merged timestamps determine bin cutoffs. Within-interface frame order and all
    frame fields survive; movements across interfaces are explicit in the audit.
    """
    from itertools import zip_longest

    destination.parent.mkdir(parents=True, exist_ok=True)
    audit = destination.with_suffix(".clock.jsonl")
    rows, previous = [], {}
    changed, largest = 0, Decimal(0)
    try:
        with source.open(newline="") as inp, log_path.open() as log:
            reader = csv.DictReader(inp)
            fields = reader.fieldnames
            offset = None
            for line, pair in enumerate(zip_longest(reader, log), 2):
                row, original = pair
                if row is None or original is None:
                    raise ValueError("replay row count differs")
                timestamp, interface, frame = original.split()
                timestamp = float(timestamp.strip("()"))
                arb, payload = frame.split("#")
                if offset is None:
                    offset = timestamp - float(row["timestamp"])
                if (
                    round(timestamp - offset, 6),
                    arb,
                    payload,
                    int(interface in {"vcan1", "vcan3", "vcan5", "vcan7"}),
                ) != (
                    round(float(row["timestamp"]), 6),
                    row["arbitration_id"],
                    row["data_field"],
                    int(row["attack"]),
                ):
                    raise ValueError(
                        f"replay row/interface alignment differs at line {line}"
                    )
                raw_time = Decimal(row["timestamp"])
                if not raw_time.is_finite():
                    raise ValueError("nonfinite replay clock")
                effective = max(previous.get(interface, raw_time), raw_time)
                delta = effective - raw_time
                if delta > bound:
                    raise ValueError(
                        f"per-interface clock correction exceeds {bound}s at row {line}"
                    )
                old_token = row["timestamp"]
                if delta:
                    changed += 1
                    largest = max(largest, delta)
                    row["timestamp"] = str(effective)
                previous[interface] = effective
                rows.append((effective, line, interface, old_token, delta, row))
        # Stable ties retain original arrival order; each interface is monotonic.
        rows.sort(key=lambda item: item[0])
        moved = 0
        with destination.open("w", newline="") as out, audit.open("w") as sidecar:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            for line, (_, old_line, interface, old_token, delta, row) in enumerate(
                rows, 2
            ):
                moved += old_line != line
                if old_line != line or delta:
                    sidecar.write(
                        json.dumps(
                            dict(
                                original_csv_line=old_line,
                                derived_csv_line=line,
                                interface=interface,
                                original=old_token,
                                effective=row["timestamp"],
                                delta_seconds=str(delta),
                            )
                        )
                        + "\n"
                    )
                writer.writerow(row)
    except Exception:
        destination.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        raise
    return dict(
        method="per-interface prefix maximum, then stable chronological merge; within-interface order preserved",
        changed_rows=changed,
        moved_rows=moved,
        rows=len(rows),
        maximum_correction_seconds=str(largest),
        bound_seconds=str(bound),
        raw_sha256=file_hash(source),
        derived_sha256=file_hash(destination),
        audit=str(audit),
        audit_sha256=file_hash(audit),
    )


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        self.parent[max(a, b)] = min(a, b)


def acquisition_overlap(left, right):
    if left["vehicle"] != right["vehicle"] or max(
        left["acquisition_start"], right["acquisition_start"]
    ) > min(left["acquisition_end"], right["acquisition_end"]):
        return False
    virtual_left = left.get("clock_domain") == "virtual_replay"
    virtual_right = right.get("clock_domain") == "virtual_replay"
    if virtual_left and virtual_right:
        return bool(set(left["interfaces"]) & set(right["interfaces"]))
    if virtual_left != virtual_right:
        return False
    return True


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
