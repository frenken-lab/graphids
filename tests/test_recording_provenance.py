import csv
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from graphids._fs import file_hash
from graphids.data.ctat import (
    pinned_path,
    repair_clock,
    source_groups,
)
from graphids.data.recordings import CANRecordingManifest, Recording


def test_bounded_clock_repair_preserves_order_and_frame_fields(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "timestamp,arbitration_id,data_field,attack\n1.0002,A,01,0\n1.0001,B,02,1\n1.0003,C,03,0\n"
    )
    before = raw.read_bytes()
    derived = tmp_path / "derived.csv"
    result = repair_clock(raw, derived)
    rows = list(csv.DictReader(derived.open()))
    assert raw.read_bytes() == before
    assert [r["arbitration_id"] for r in rows] == ["A", "B", "C"]
    assert [r["timestamp"] for r in rows] == ["1.0002", "1.0002", "1.0003"]
    assert [r["data_field"] for r in rows] == ["01", "02", "03"]
    assert [r["attack"] for r in rows] == ["0", "1", "0"]
    assert result["changed_rows"] == 1
    assert Decimal(result["maximum_correction_seconds"]) == Decimal(".0001")
    with pytest.raises(ValueError, match="exceeds"):
        repair_clock(raw, tmp_path / "rejected.csv", Decimal(".00001"))
    assert not (tmp_path / "rejected.csv").exists()


def test_replay_provenance_checks_attack_labels_against_interfaces(tmp_path):
    from graphids.data.ctat import compare_log

    raw = tmp_path / "raw.csv"
    log = tmp_path / "replay.log"
    raw.write_text(
        "timestamp,arbitration_id,data_field,attack\n100.0,A,01,0\n100.01,B,02,1\n"
    )
    log.write_text("(1.0) vcan0 A#01\n(1.01) vcan1 B#02\n")
    assert compare_log(raw, log, interface_labels=True)[
        "labels_from_replay_interfaces_verified"
    ]
    raw.write_text(raw.read_text().replace("B,02,1", "B,02,0"))
    with pytest.raises(ValueError, match="timed frame differs"):
        compare_log(raw, log, interface_labels=True)


def test_replay_merge_preserves_interface_order_and_audits_movements(tmp_path):
    from graphids.data.ctat import repair_replay_clock

    raw = tmp_path / "raw.csv"
    log = tmp_path / "replay.log"
    derived = tmp_path / "derived.csv"
    raw.write_text(
        "timestamp,arbitration_id,data_field,attack\n100.0,A,01,0\n100.02,B,02,1\n100.01,C,03,0\n100.0099,D,04,0\n"
    )
    log.write_text(
        "(1.0) vcan0 A#01\n(1.02) vcan1 B#02\n(1.01) vcan0 C#03\n(1.0099) vcan0 D#04\n"
    )
    before = raw.read_bytes()
    report = repair_replay_clock(raw, log, derived)
    rows = list(csv.DictReader(derived.open()))
    assert [r["arbitration_id"] for r in rows] == ["A", "C", "D", "B"]
    assert [r["timestamp"] for r in rows] == ["100.0", "100.01", "100.01", "100.02"]
    assert [r["attack"] for r in rows] == ["0", "0", "0", "1"]
    assert report["moved_rows"] == 3
    assert report["changed_rows"] == 1
    assert len(Path(report["audit"]).read_text().splitlines()) == 3
    assert raw.read_bytes() == before
    with pytest.raises(ValueError, match="per-interface clock correction exceeds"):
        repair_replay_clock(raw, log, tmp_path / "rejected.csv", Decimal(".00001"))


def test_capture_overlap_respects_replay_bus_domains():
    from graphids.data.ctat import acquisition_overlap

    left = dict(
        vehicle="v",
        acquisition_start=0,
        acquisition_end=10,
        interfaces=["vcan4", "vcan5"],
        clock_domain="virtual_replay",
    )
    right = dict(
        left, acquisition_start=5, acquisition_end=15, interfaces=["vcan6", "vcan7"]
    )
    assert not acquisition_overlap(left, right)
    assert acquisition_overlap(left, dict(right, interfaces=["vcan5"]))
    assert acquisition_overlap(
        dict(left, clock_domain="physical"), dict(right, clock_domain="physical")
    )
    assert not acquisition_overlap(left, dict(right, clock_domain="physical"))


@pytest.mark.parametrize("intermediate", ["unselected", "0-unselected"])
def test_reviewed_group_reconstruction_rejects_cross_role_reuse_and_ignores_targets(
    intermediate,
):
    def recording(key, role):
        return Recording(
            key=key,
            dataset="source",
            vehicle="vehicle",
            session=f"capture-group:{key}",
            path=f"/missing/{key}",
            sha256=key * 64,
            role=role,
        )

    a, b = recording("a", "train_query"), recording("b", "val_query")
    manifest = CANRecordingManifest((a, b), provenance_reviewed=True)
    proof = dict(
        recordings=[
            dict(
                key=r.key,
                path=r.key,
                role=r.role,
                vehicle=r.vehicle,
                acquisition_start=i * 10,
                acquisition_end=i * 10 + 1,
            )
            for i, r in enumerate((a, b))
        ]
        + [
            dict(
                key="target",
                path="/target-must-not-be-opened",
                role="target_attack_test",
            )
        ]
    )
    review = dict(aliases=[["a"], ["b"]], candidate_reuse=[])
    assert set(source_groups(manifest, proof, review)) == {"a", "b"}
    # Reuse closure must include an unselected intermediate capture.
    review["candidate_reuse"] = [
        dict(paths=["a", intermediate]),
        dict(paths=[intermediate, "b"]),
    ]
    with pytest.raises(ValueError, match="identity/group differs"):
        source_groups(manifest, proof, review)
    # Even a manipulated manifest matching the recomputed session cannot hide
    # a group split across train/validation.
    session = "capture-group:" + min("a", intermediate)
    manifest = replace(
        manifest,
        records=(replace(a, session=session), replace(b, session=session)),
    )
    with pytest.raises(ValueError, match="reuse group crosses roles"):
        source_groups(manifest, proof, review)


def test_relocated_upstream_requires_exact_pin_and_content(tmp_path):
    path = tmp_path / "pinned.log"
    path.write_text("original upstream frames")
    original = dict(
        url="https://example.invalid/pinned-commit/log",
        source="vehicle/log",
        repository="curator",
        commit="pinned-commit",
        sha256=file_hash(path),
        download="/old/missing/log",
    )
    replacement = dict(original, download=str(path))
    assert pinned_path(original, {original["url"]: replacement}) == path
    replacement["commit"] = "new-commit"
    with pytest.raises(ValueError, match="identity differs"):
        pinned_path(original, {original["url"]: replacement})
    replacement["commit"] = original["commit"]
    path.write_text("modified frames")
    with pytest.raises(ValueError, match="upstream source changed"):
        pinned_path(original, {original["url"]: replacement})
