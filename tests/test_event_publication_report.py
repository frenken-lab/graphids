"""Publication exports must preserve evidence identity and reuse exclusions."""

from copy import deepcopy

import pytest

from graphids._fs import file_hash
from graphids.data.inventory import PENDING, audit_inventory
from scripts.event_publication_report import (
    METRICS,
    graph_summary,
    novelty_row,
    objective_row,
    verify_links,
)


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


def test_transitive_alias_hash_and_reuse_groups_propagate_inspection():
    records = [
        record("a", group="g", status="historically_inspected_or_reuse_connected"),
        record("b", group="g", aliases=["b", "shared"]),
        record("c", aliases=["c", "shared"], sha256="same-bytes"),
        record("d", sha256="same-bytes"),
        record("e"),
    ]
    audit = audit_inventory(inventory(*records))
    assert audit["counts"]["known_reuse_groups"] == 2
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


def test_graph_summary_uses_paired_seeds_and_sample_standard_deviation():
    pairs = [
        dict(
            seed=seed,
            graph=dict.fromkeys(METRICS, g),
            no_graph=dict.fromkeys(METRICS, n),
        )
        for seed, g, n in [(4, 0.8, 0.5), (9, 0.6, 0.7)]
    ]
    summary = graph_summary(pairs)["metrics"]["aggregate_ap"]
    assert summary["graph_mean"] == pytest.approx(0.7)
    assert summary["graph_sample_sd"] == pytest.approx(0.1414213562)
    assert summary["delta_mean"] == pytest.approx(0.1)
    assert summary["delta_sample_sd"] == pytest.approx(0.2828427125)
    assert summary["positive_pairs"] == 1
    pairs[1]["seed"] = 4
    with pytest.raises(ValueError, match="independent seeds"):
        graph_summary(pairs)


def test_artifact_links_reject_changed_content_and_conflicting_claims(tmp_path):
    path = tmp_path / "report.json"
    path.write_text("original")
    link = dict(path=str(path), sha256=file_hash(path))
    verified = {}
    verify_links([link], verified)
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_links([link | dict(sha256="wrong")], verified)
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_links([link], {})


def test_objective_selection_is_earliest_tie_and_uses_actual_last_epochs():
    run = dict(
        learning_curve=[
            dict(epoch=1, ap=0.8),
            dict(epoch=2, ap=0.8),
            dict(epoch=3, ap=0.2),
        ],
        selected_epoch=1,
        aggregate=dict(metrics=dict(frame_ap=0.8)),
        non_dos=dict(metrics=dict(frame_ap=0.3)),
        family_macro_ap=0.4,
        recording_macro_ap=0.5,
        final_ap=0.2,
        by_family={},
    )
    training = dict(
        total_updates=6,
        by_epoch={str(i): dict(updates=2, frames=10) for i in (1, 2, 3)},
    )
    row = objective_row("test", run, training)
    assert row["last20_mean"] == pytest.approx(0.6)
    assert row["training_frames"] == 30
    run["selected_epoch"] = 2
    with pytest.raises(ValueError, match="earliest best AP"):
        objective_row("test", run, training)


def test_normal_budget_and_all_negative_false_positives_have_distinct_denominators():
    point = dict(
        requested_fpr=0.01, normal_frames=100, allowed_fp=1, combined_feasible=True
    )

    def decisions(fp, n):
        return {
            k: dict(fp=fp, negatives=n, physical_rows=n)
            for k in ("classifier", "combined_at_budget")
        }

    report = dict(
        selected_epoch=7,
        physical_rows=1000,
        budget_points=[point],
        aggregate=dict(
            budgets=[dict(requested_fpr=0.01, **decisions(9, 1000))], novelty=dict(fp=0)
        ),
        normal_exposure=dict(budgets=[dict(requested_fpr=0.01, **decisions(1, 100))]),
        by_family=dict(random_id_fuzzing=dict(budgets=[dict(requested_fpr=0.01)])),
    )
    row = novelty_row("test", report, rate=0.01)
    assert row["all_frame_decisions"]["classifier"]["fp"] == 9
    assert row["normal_decisions"]["classifier"]["fp"] == 1
    report["normal_exposure"]["budgets"][0]["classifier"]["fp"] = 2
    with pytest.raises(ValueError, match="normal budget exceeded"):
        novelty_row("test", report, rate=0.01)
