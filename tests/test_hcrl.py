"""Publisher-format fixtures exercise payload length and direct sender flags."""

import json
from decimal import Decimal
from io import StringIO

import pytest

from graphids.data.hcrl import original_rows, write_capture


def test_original_flags_ragged_lengths_and_ambient_frames():
    rows = list(
        original_rows(
            StringIO(
                "1478195721.905736,02b0,5,ff,7f,00,05,49,R\n"
                "1478195721.905737,0000,0,T\n"
            ),
            normal=False,
        )
    )
    assert rows == [
        dict(
            timestamp="1478195721.905736",
            arbitration_id="2B0",
            data_field="FF7F000549",
            attack=0,
        ),
        dict(
            timestamp="1478195721.905737", arbitration_id="0", data_field="", attack=1
        ),
    ]
    ambient = list(
        original_rows(
            StringIO(
                "Timestamp: 1479121434.850202 ID: 0350 000 DLC: 8 05 28 84 66 6d 00 00 a2\n"
            ),
            normal=True,
        )
    )
    assert ambient[0]["data_field"] == "052884666D0000A2"
    assert ambient[0]["attack"] == 0


@pytest.mark.parametrize(
    "row",
    [
        "1,0010,2,FF,R",
        "1,0010,1,FF,00,T",
        "1,0010,1,F,T",
        "1,0010,1,GG,T",
        "1,0010,1,FF,0",
        "nan,0010,1,FF,R",
        "1,20000000,1,FF,R",
        "1,0010,9,FF,T",
    ],
)
def test_malformed_original_frames_fail_without_inferring_labels(row):
    with pytest.raises(ValueError, match="original HCRL row 1"):
        list(original_rows(StringIO(row + "\n"), normal=False))


def test_bounded_clock_repair_keeps_physical_order_payload_and_sender_labels(tmp_path):
    rows = "1.0,10,1,FF,R\n1.1,10,0,T\n1.0999,20,1,AA,R\n"
    output = tmp_path / "capture.csv"
    receipt = write_capture(
        StringIO(rows), output, normal=False, clock_bound=Decimal(".001")
    )
    assert receipt["count"] == 3 and receipt["positives"] == 1
    assert receipt["corrected_rows"] == 1
    assert output.read_text().splitlines()[1:] == [
        "1.0,10,FF,0",
        "1.1,10,,1",
        "1.1,20,AA,0",
    ]
    audit = json.loads(output.with_suffix(".clock.jsonl").read_text())
    assert audit["row"] == 3 and audit["delta_seconds"] == "0.0001"
    failed = tmp_path / "failed.csv"
    with pytest.raises(ValueError, match="clock defect"):
        write_capture(StringIO(rows), failed, normal=False)
    assert not failed.exists() and not failed.with_suffix(".clock.jsonl").exists()
