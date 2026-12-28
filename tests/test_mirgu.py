"""CAN-MIRGU physical-row, direct-label and ambiguous-metadata boundaries."""

import hashlib
from io import BytesIO

import pytest

from graphids.data.mirgu import inspect_metadata, parse_frame, write_capture


def test_ingestion_keeps_equal_times_lengths_labels_and_row_order(tmp_path):
    raw = (
        b"(1698230020.000001) can0 02b0#FF007F 0\n"
        b"(1698230020.000001) can0 000# 1\n"
        b"(1698230020.000003) can0 1FFFFFFF#AA 0\n"
    )
    target = tmp_path / "capture.csv"
    receipt = write_capture(BytesIO(raw), target, verified_normal=False)
    assert target.read_text().splitlines()[1:] == [
        "1698230020.000001,2B0,FF007F,0",
        "1698230020.000001,0,,1",
        "1698230020.000003,1FFFFFFF,AA,0",
    ]
    assert receipt["frames"] == 3 and receipt["positive_labels"] == 1
    assert receipt["first_time_us"] == 1698230020000001
    assert receipt["equal_timestamp_rows"] == 1 and receipt["corrected_rows"] == 0
    assert receipt["payload_length_counts"] == {0: 1, 1: 1, 3: 1}
    # Direct label changes cannot change the label-free identity hashes.
    other = write_capture(
        BytesIO(raw.replace(b"# 1", b"# 0")),
        tmp_path / "other.csv",
        verified_normal=False,
    )
    assert other["physical_sequence_sha256"] == receipt["physical_sequence_sha256"]
    assert other["positive_labels"] == 0


@pytest.mark.parametrize(
    "row",
    [
        b"(1.000000) can0 100#FF",  # Missing sender label.
        b"(1.000000) can0 100#FF 2",
        b"(1.000000) can0 100#F 0",
        b"(1.000000) can0 100#GG 0",
        b"(1.000000) can0 20000000#00 0",
        b"(1.000000) can0 100#001122334455667788 0",
        b"(nan) can0 100#00 0",
        b"(1.00000) can0 100#00 0",
    ],
)
def test_malformed_physical_row_is_rejected(row):
    with pytest.raises(ValueError, match="physical row 7"):
        parse_frame(row, 7)


@pytest.mark.parametrize("defect", ["regression", "interfaces", "normal_label"])
def test_invalid_capture_never_publishes_partial_canonical_file(tmp_path, defect):
    first = b"(1.000000) can0 100#FF 0\n"
    last = {
        "regression": b"(0.999999) can0 100#FF 0\n",
        "interfaces": b"(1.000001) can1 100#FF 0\n",
        "normal_label": b"(1.000001) can0 100#FF 1\n",
    }[defect]
    target = tmp_path / "capture.csv"
    with pytest.raises(ValueError):
        write_capture(BytesIO(first + last), target, verified_normal=True)
    assert not target.exists() and not target.with_suffix(".csv.partial").exists()


def test_metadata_reader_preserves_duplicate_occurrences_and_source_bytes():
    raw = b'{"capture":{"note":"literal ,} and escaped \\" quote","interval":1.000001,"interval":2.000002,},}'
    receipt = inspect_metadata(raw)
    assert receipt["original_sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["duplicate_keys"] == [
        dict(path=["capture", "interval"], occurrences=2)
    ]
    assert len(receipt["omitted_trailing_comma_byte_offsets"]) == 2
    pairs = receipt["document"]["object_pairs"][0][1]["object_pairs"]
    assert pairs[1:] == [["interval", "1.000001"], ["interval", "2.000002"]]


def test_metadata_reader_does_not_accept_arbitrary_syntax_repair():
    with pytest.raises(ValueError):
        inspect_metadata(b'{"capture": missing_value,}')
