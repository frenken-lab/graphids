"""Conservative acquisition-group closure without automatic approval."""

from __future__ import annotations

from collections import Counter, defaultdict

PENDING = "candidate_pending_provenance_and_inspection_audit"
STATUSES = {
    PENDING,
    "source_used_or_reuse_connected",
    "historically_inspected_or_reuse_connected",
    "excluded_pending_vehicle_identity_review",
}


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
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    known = {}
    for i, r in enumerate(records):
        if not r["group"] or not r["sha256"]:
            raise ValueError("inventory lacks reuse identity")
        tokens = [("group", r["group"]), ("sha256", r["sha256"])]
        tokens += [("alias", p) for p in set(r["aliases"]) | {r["path"]}]
        for token in tokens:
            if token in known:
                parent[find(i)] = find(known[token])
            known[token] = i
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[find(i)].append(r)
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
