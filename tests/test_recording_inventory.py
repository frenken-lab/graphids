"""Acquisition closure, prior-use exclusions and refusal to infer approval."""

from copy import deepcopy

import pytest

from graphids.data.inventory import PENDING, audit_inventory


def record(name, *, group=None, status=PENDING, vehicle="vehicle", **kwargs):
    return (
        dict(
            path=name,
            group=group or name,
            aliases=[name],
            sha256=f"hash-{name}",
            status=status,
            source_roles=[],
            vehicle=vehicle,
            vehicle_candidates=[vehicle] if vehicle else [],
            modality="injection",
            bad_clock=0,
            bad_payload=0,
            bad_labels=0,
        )
        | kwargs
    )


def inventory(*records):
    from collections import Counter

    return dict(
        records=list(records),
        counts=dict(
            canonical_recordings=len(records),
            by_status=dict(Counter(r["status"] for r in records)),
        ),
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_transitive_alias_hash_and_reuse_groups_propagate_inspection(reverse):
    records = [
        record("a", group="g", status="historically_inspected_or_reuse_connected"),
        record("b", group="g", aliases=["b", "shared"]),
        record("c", aliases=["c", "shared"], sha256="same-bytes"),
        record("d", sha256="same-bytes"),
        record("e"),
    ]
    if reverse:
        records.reverse()
    audit = audit_inventory(inventory(*records))
    assert audit["counts"]["known_reuse_groups"] == 2
    assert {r["path"]: r["audit_group"] for r in audit["records"]} == {
        "a": "a",
        "b": "a",
        "c": "a",
        "d": "a",
        "e": "e",
    }
    assert {
        r["path"]
        for r in audit["records"]
        if r["review_disposition"] == "excluded_prior_use_or_inspection"
    } == {"a", "b", "c", "d"}
    assert all(not r["approved_for_evaluation"] for r in audit["records"])


def test_identity_conflict_excludes_connected_candidate_even_with_own_vehicle():
    audit = audit_inventory(
        inventory(
            record(
                "alias-conflict",
                group="g",
                status="excluded_pending_vehicle_identity_review",
                vehicle=None,
                vehicle_candidates=["one", "two"],
            ),
            record("plausible-candidate", group="g", vehicle="one"),
        )
    )
    assert {r["review_disposition"] for r in audit["records"]} == {
        "requires_identity_review"
    }
    assert audit["counts"]["candidate_dispositions"] == {"requires_identity_review": 1}


def test_defects_propagate_but_clean_metadata_never_approves_holdout():
    audit = audit_inventory(
        inventory(
            record("bad-clock", group="g", bad_clock=2),
            record("clean-copy", group="g"),
            record("normal", modality="normal"),
        )
    )
    by_path = {r["path"]: r for r in audit["records"]}
    assert by_path["clean-copy"]["group_reasons"] == ["bad_clock"]
    assert by_path["clean-copy"]["review_disposition"] == "requires_ingestion_review"
    assert (
        by_path["normal"]["review_disposition"]
        == "requires_provenance_and_inspection_review"
    )
    assert audit["counts"]["candidate_clean_normal_recordings"] == 1
    assert audit["counts"]["approved_recordings"] == 0


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda d: d["records"].append(deepcopy(d["records"][0])),
            "duplicate canonical",
        ),
        (
            lambda d: d["records"][0].update(status="approved"),
            "unknown inventory status",
        ),
        (
            lambda d: d["counts"].update(canonical_recordings=2),
            "inventory total mismatch",
        ),
    ],
)
def test_inventory_rejects_malformed_or_unreviewed_status(change, message):
    data = inventory(record("a"))
    change(data)
    with pytest.raises(ValueError, match=message):
        audit_inventory(data)
