"""Conservative acquisition-group closure without automatic approval."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from graphids._fs import file_hash
from graphids.exp.provenance import source_provenance
from graphids.paths import PROJECT_ROOT

PENDING = "candidate_pending_provenance_and_inspection_audit"
STATUSES = {
    PENDING,
    "source_used_or_reuse_connected",
    "historically_inspected_or_reuse_connected",
    "excluded_pending_vehicle_identity_review",
}


class Components:
    """Known path connections with stable minimum-path representatives.

    Paths need not be selected inventory records: reuse intermediates still
    connect their neighbors. A connection does not establish approval.
    """

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        self.parent[max(a, b)] = min(a, b)


def audit_inventory(inventory):
    """Close known reuse/alias/hash links before assigning review dispositions.

    Missing overlap links never establish independence. No outcome in this audit
    approves a record: even clean candidates still need acquisition and prior-
    inspection evidence. Ingestion defects propagate through the whole group.
    """
    records = inventory["records"]
    paths = [r["path"] for r in records]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate canonical inventory path")
    if not all(r["status"] in STATUSES for r in records):
        raise ValueError("unknown inventory status")
    components = Components()
    known = {}
    for r in records:
        if not r["group"] or not r["sha256"]:
            raise ValueError("inventory lacks reuse identity")
        tokens = [("group", r["group"]), ("sha256", r["sha256"])]
        tokens += [("alias", p) for p in set(r["aliases"]) | {r["path"]}]
        for token in tokens:
            if token in known:
                components.union(r["path"], known[token])
            known[token] = r["path"]
    groups = defaultdict(list)
    for r in records:
        groups[components.find(r["path"])].append(r)
    audited = []
    for members in groups.values():
        statuses = {r["status"] for r in members}
        vehicles = {v for r in members for v in r["vehicle_candidates"]}
        reasons = []
        if "source_used_or_reuse_connected" in statuses or any(
            r["source_roles"] for r in members
        ):
            reasons.append("source_used_or_reuse_connected")
        if "historically_inspected_or_reuse_connected" in statuses:
            reasons.append("historically_inspected_or_reuse_connected")
        if (
            "excluded_pending_vehicle_identity_review" in statuses
            or len(vehicles) != 1
            or any(r["vehicle"] not in vehicles for r in members)
        ):
            reasons.append("vehicle_identity_unresolved")
        for field in ("bad_clock", "bad_payload", "bad_labels"):
            if any(r[field] > 0 for r in members):
                reasons.append(field)
        if any(
            r in reasons
            for r in (
                "source_used_or_reuse_connected",
                "historically_inspected_or_reuse_connected",
            )
        ):
            disposition = "excluded_prior_use_or_inspection"
        elif "vehicle_identity_unresolved" in reasons:
            disposition = "requires_identity_review"
        elif reasons:
            disposition = "requires_ingestion_review"
        else:
            disposition = "requires_provenance_and_inspection_review"
        group = min(r["path"] for r in members)
        for r in members:
            audited.append(
                r
                | dict(
                    audit_group=group,
                    review_disposition=disposition,
                    group_reasons=reasons,
                    approved_for_evaluation=False,
                )
            )
    audited.sort(key=lambda r: r["path"])
    candidates = [r for r in audited if r["status"] == PENDING]
    counts = dict(
        canonical_recordings=len(records),
        known_reuse_groups=len(groups),
        original_status_counts=dict(Counter(r["status"] for r in records)),
        review_dispositions=dict(Counter(r["review_disposition"] for r in audited)),
        original_candidates=len(candidates),
        candidate_dispositions=dict(
            Counter(r["review_disposition"] for r in candidates)
        ),
        candidate_normal_recordings=sum(r["modality"] == "normal" for r in candidates),
        candidate_clean_normal_recordings=sum(
            r["modality"] == "normal"
            and r["review_disposition"] == "requires_provenance_and_inspection_review"
            for r in candidates
        ),
        approved_recordings=0,
    )
    if counts["canonical_recordings"] != inventory["counts"]["canonical_recordings"]:
        raise ValueError("inventory total mismatch")
    if counts["original_status_counts"] != inventory["counts"]["by_status"]:
        raise ValueError("inventory status mismatch")
    return dict(status="review_required", counts=counts, records=audited)


WINDOW = 64
MASK = (1 << 64) - 1
BASE = 1000003


def inspect_recording(task):
    root, expected = task
    path = Path(root) / expected["path"]
    digest = file_hash(path)
    if digest != expected["sha256"]:
        raise ValueError(f"raw hash changed: {path}")
    fingerprints = {}
    queue = deque()
    rolling = 0
    power = pow(BASE, WINDOW - 1, 1 << 64)
    ids = Counter()
    bad_clock = []
    bad_payload = []
    bad_labels = []
    positives = ties = rows = 0
    first = last = None
    with path.open(newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            rows += 1
            timestamp = float(row["timestamp"])
            if not math.isfinite(timestamp) or (last is not None and timestamp < last):
                bad_clock.append(line)
            ties += last == timestamp
            first = timestamp if first is None else first
            last = timestamp
            payload = row["data_field"]
            try:
                data = bytes.fromhex(payload)
                if len(data) > 8 or len(data) * 2 != len(payload):
                    raise ValueError("invalid payload")
            except ValueError:
                bad_payload.append(line)
            label = row["attack"]
            if label not in ("0", "1"):
                bad_labels.append(line)
            positives += label == "1"
            ids[row["arbitration_id"]] += 1
            # Zero event labels are used only for reuse detection, never normality.
            if label != "0":
                continue
            token = int.from_bytes(
                hashlib.blake2b(
                    (row["arbitration_id"] + "#" + payload).encode(), digest_size=8
                ).digest(),
                "little",
            )
            if len(queue) == WINDOW:
                old, _ = queue.popleft()
                rolling = (rolling - old * power) & MASK
            rolling = (rolling * BASE + token) & MASK
            queue.append((token, line))
            # Content-defined sampling is invariant to offsets in the file.
            if len(queue) == WINDOW and rolling % 512 == 0:
                exact = hashlib.sha256(
                    b"".join(x.to_bytes(8, "little") for x, _ in queue)
                ).hexdigest()
                fingerprints.setdefault(exact, [queue[0][1], line])
    report = dict(expected)
    report.update(
        actual_sha256=digest,
        rows=rows,
        first_timestamp=first,
        last_timestamp=last,
        span_seconds=last - first,
        positive_rows=positives,
        bad_clock=len(bad_clock),
        bad_payload=len(bad_payload),
        bad_labels=len(bad_labels),
        bad_clock_line_examples=bad_clock[:10],
        bad_payload_line_examples=bad_payload[:10],
        equal_timestamp_rows=ties,
        distinct_ids=len(ids),
        sampled_windows=len(fingerprints),
        # Exact estimate from build_snapshots, without allocating dense arrays.
        unanchored_snapshot_bytes_10ms=(int((last - first) / 0.01) + 1)
        * (len(ids) * 110 + 33),
    )
    return report, fingerprints


def review_recordings(raw_root, inventory_path, output, workers=8):
    """Publish hash-bound reuse leads without approving an acquisition."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run recording review inside a Slurm allocation")
    inventory = json.loads(inventory_path.read_text())
    groups = defaultdict(list)
    for dataset in inventory["datasets"].values():
        for item in dataset["files"]:
            groups[item["sha256"]].append(item)
    tasks = [(str(raw_root), items[0]) for items in groups.values()]
    report = {
        "version": 1,
        "provenance_reviewed": False,
        "fit_ready": False,
        "implementation_commit": source_provenance(PROJECT_ROOT)[0],
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": {
            "window_frames": WINDOW,
            "sampling_modulus": 512,
            "stream": "ordered zero-event-label ID/payload pairs; timestamps omitted",
            "interpretation": "candidate reuse only; absence is not independence",
        },
        "aliases": [[x["path"] for x in items] for items in groups.values()],
        "recordings": [],
        "candidate_reuse": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    index = defaultdict(list)
    pairs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec, fingerprints in pool.map(inspect_recording, tasks):
            key = rec["path"]
            report["recordings"].append(rec)
            for fingerprint, lines in fingerprints.items():
                for other, other_lines in index[fingerprint]:
                    pair = pairs.setdefault(
                        (other, key), {"matching_windows": 0, "examples": []}
                    )
                    pair["matching_windows"] += 1
                    if len(pair["examples"]) < 3:
                        pair["examples"].append([other_lines, lines])
                index[fingerprint].append((key, lines))
            print(f"inspected {key}: {rec['rows']} rows", flush=True)
            (output / "progress.json").write_text(
                json.dumps(
                    {"completed": len(report["recordings"]), "total": len(tasks)}
                )
            )
    report["candidate_reuse"] = [
        {"paths": list(pair), **evidence} for pair, evidence in sorted(pairs.items())
    ]
    (output / "recording-review.json").write_text(json.dumps(report, indent=2))
    print(f"finished: {len(tasks)} canonical recordings; {len(pairs)} reuse leads")
    return report
