"""Provenance identity checks must never manufacture evaluation approval."""

import hashlib
from copy import deepcopy
from io import BytesIO

import pytest

from graphids.data.inventory import PENDING
from graphids.data.provenance import (
    identity_corrected_inventory,
    pinned_url,
    resolved_identities,
    stream_identity,
    summarize_history,
)


def test_streamed_clock_qc_preserves_byte_identity_and_exposes_backsteps():
    data = b"(10.0) can0 123#00\n(10.0) can0 123#01\n(9.5) can1 456#02"

    class ShortReads(BytesIO):
        def read(self, size):
            return super().read(min(size, 7))

    result = stream_identity(ShortReads(data), clock=True)
    assert result == dict(
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        rows=3,
        first_timestamp=10.0,
        last_timestamp=9.5,
        decreasing_clock_rows=1,
        span_seconds=-0.5,
        interfaces=["can0", "can1"],
    )
    assert stream_identity(BytesIO(data)) == {k: result[k] for k in ("sha256", "bytes")}


@pytest.mark.parametrize(
    "data,options,message",
    [
        (b"", {}, "empty upstream"),
        (b"1234", {"max_bytes": 3}, "byte limit"),
        (b"(nan) can0 123#00\n", {"clock": True}, "nonfinite"),
        (b"not-a-log\n", {"clock": True}, "timestamp/interface"),
    ],
)
def test_invalid_remote_content_fails_closed(data, options, message):
    with pytest.raises(ValueError, match=message):
        stream_identity(BytesIO(data), **options)


def test_remote_source_must_match_immutable_repository_and_path():
    entry = dict(repository="can-ml", commit="a" * 40, source="vehicle/capture.csv")
    entry["url"] = (
        "https://api.bitbucket.org/2.0/repositories/brooke-lampe/"
        f"can-ml/src/{'a' * 40}/vehicle/capture.csv"
    )
    assert pinned_url(entry) == entry["url"]
    for changes in (
        {"commit": "master"},
        {"url": "https://example.org/capture.csv"},
        {"source": "../capture.csv"},
    ):
        with pytest.raises(ValueError):
            pinned_url(entry | changes)


def test_exact_label_identity_resolves_vehicle_but_never_approves_a_holdout():
    record = dict(
        path="local",
        aliases=["local", "alias"],
        sha256="exact-bytes",
        vehicle_candidates=["traverse", "silverado"],
    )
    check = dict(
        local="local",
        aliases=["alias", "local"],
        status="verified_remote_identity",
        exact_local_hash_match=True,
        identity={"sha256": "exact-bytes"},
        source="traverse/post-attack-labeled/capture.csv",
        claimed_vehicle="traverse",
        url="pinned-url",
    )
    result = resolved_identities([record], [check])[0]
    assert result["vehicle"] == "traverse" and result["identity_resolved"]
    assert not result["approved_for_evaluation"]
    assert (
        "original acquisition and replay-base lineage"
        in result["remaining_requirements"]
    )
    assert record["vehicle_candidates"] == ["traverse", "silverado"]
    for changes in (
        {"exact_local_hash_match": False},
        {"identity": {"sha256": "different"}},
        {"claimed_vehicle": "impala"},
        {"aliases": ["local"]},
        {"status": "review_unresolved"},
    ):
        failed = resolved_identities([record], [check | changes])[0]
        assert failed["vehicle"] is None and not failed["identity_resolved"]
        assert not failed["approved_for_evaluation"]
    with pytest.raises(ValueError, match="duplicate"):
        resolved_identities([record], [check, check])


def test_history_counts_evaluation_activity_without_inventing_file_attribution():
    history = dict(
        databases=[
            dict(
                path="database",
                unchanged=True,
                runs=[
                    dict(
                        run_uuid="test",
                        experiment="set01",
                        evaluation_metric_keys=["test/ap"],
                    ),
                    dict(run_uuid="fit", experiment="set01", evaluation_metric_keys=[]),
                ],
            )
        ]
    )
    result = summarize_history(history)
    assert result["databases"][0]["evaluation_runs"] == 1
    assert result["databases"][0]["run_ids"] == ["test"]
    changed = deepcopy(history)
    changed["databases"][0]["unchanged"] = False
    with pytest.raises(ValueError, match="changed"):
        summarize_history(changed)


def test_corrected_identity_clears_group_conflict_without_erasing_prior_use():
    base = dict(
        status=PENDING,
        source_roles=[],
        modality="injection",
        bad_clock=0,
        bad_payload=0,
        bad_labels=0,
        vehicle="traverse",
        vehicle_candidates=["traverse"],
    )
    records = [
        base
        | dict(
            path="conflict",
            aliases=["conflict"],
            sha256="a",
            group="g",
            vehicle=None,
            vehicle_candidates=["traverse", "silverado"],
            status="excluded_pending_vehicle_identity_review",
        ),
        base | dict(path="related", aliases=["related"], sha256="b", group="g"),
        base
        | dict(
            path="source",
            aliases=["source"],
            sha256="c",
            group="s",
            status="source_used_or_reuse_connected",
            source_roles=["train_query"],
        ),
    ]
    readiness = dict(records=records)
    before = deepcopy(readiness)
    corrections = [
        dict(
            path=path,
            vehicle="traverse",
            identity_resolved=True,
            upstream_url="pinned-url",
        )
        for path in ("conflict", "source")
    ]
    projected = identity_corrected_inventory(readiness, corrections)
    rows = {r["path"]: r for r in projected["records"]}
    assert readiness == before
    assert (
        rows["related"]["review_disposition"]
        == "requires_provenance_and_inspection_review"
    )
    assert rows["source"]["review_disposition"] == "excluded_prior_use_or_inspection"
    assert (
        rows["conflict"]["pre_review_status"]
        == "excluded_pending_vehicle_identity_review"
    )
    assert projected["counts"]["approved_recordings"] == 0
    assert all(not r["approved_for_evaluation"] for r in projected["records"])
