"""Lossless CAN-MIRGU frame ingestion and explicit publisher-metadata audit."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import Counter
from typing import NamedTuple

FRAME = re.compile(
    rb"\((\d+\.\d{6})\)\s+(\S+)\s+([0-9a-fA-F]{3,8})#([0-9a-fA-F]*)\s+([01])"
)


class MirguFrame(NamedTuple):
    timestamp: str
    time_us: int
    interface: str
    arbitration_id: int
    payload: bytes
    label: int


def parse_frame(raw: bytes, number: int) -> MirguFrame:
    """Read the direct publisher label; never derive it from attack intervals."""
    match = FRAME.fullmatch(raw.rstrip(b"\r\n"))
    if match is None:
        raise ValueError(f"CAN-MIRGU physical row {number}: malformed labeled frame")
    timestamp, interface, identity, payload, label = match.groups()
    arb = int(identity, 16)
    seconds, micros = timestamp.split(b".")
    time_us = int(seconds) * 1_000_000 + int(micros)
    if arb >= 2**29 or len(payload) % 2 or len(payload) > 16 or time_us >= 2**63:
        raise ValueError(f"CAN-MIRGU physical row {number}: invalid CAN fields/clock")
    return MirguFrame(
        timestamp.decode("ascii"),
        time_us,
        interface.decode("ascii"),
        arb,
        bytes.fromhex(payload.decode("ascii")),
        int(label),
    )


def write_capture(handle, destination, *, verified_normal: bool):
    """Preserve physical order and timestamps; reject clock defects without repair.

    Payload length is inferred from publisher serialization, not a separate DLC.
    Whole-sequence hashes exclude labels; they detect exact copies, not all replay
    relationships. Temporal bounds alone do not establish session independence.
    """
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    previous, first, interface = None, None, None
    count, positives, equal_times, adjacent_duplicates = 0, 0, 0, 0
    previous_identity = None
    lengths, ids = Counter(), Counter()
    sequence, content = hashlib.sha256(), hashlib.sha256()
    try:
        with temporary.open("x", newline="") as output:
            output.write("timestamp,arbitration_id,data_field,attack\n")
            for number, raw in enumerate(handle, 1):
                frame = parse_frame(raw, number)
                if previous is not None and frame.time_us < previous:
                    raise ValueError(
                        f"CAN-MIRGU physical row {number}: clock regression"
                    )
                if interface is not None and interface != frame.interface:
                    raise ValueError(
                        f"CAN-MIRGU physical row {number}: multiple interfaces"
                    )
                if verified_normal and frame.label:
                    raise ValueError(
                        f"CAN-MIRGU physical row {number}: positive benign label"
                    )
                identity = (
                    struct.pack(">IB", frame.arbitration_id, len(frame.payload))
                    + frame.payload
                )
                physical = struct.pack(">Q", frame.time_us) + identity
                sequence.update(physical)
                content.update(identity)
                equal_times += previous == frame.time_us
                adjacent_duplicates += previous_identity == physical
                previous_identity = physical
                first = frame.time_us if first is None else first
                previous, interface = frame.time_us, frame.interface
                count += 1
                positives += frame.label
                lengths[len(frame.payload)] += 1
                ids[frame.arbitration_id] += 1
                output.write(
                    f"{frame.timestamp},{frame.arbitration_id:X},{frame.payload.hex().upper()},{frame.label}\n"
                )
            if count < 2 or previous <= first:
                raise ValueError(
                    "CAN-MIRGU capture needs at least two frames and time exposure"
                )
        temporary.rename(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return dict(
        status="complete_format_review_only",
        frames=count,
        positive_labels=positives,
        negative_labels=count - positives,
        first_time_us=first,
        last_time_us=previous,
        elapsed_seconds=(previous - first) / 1_000_000,
        interface=interface,
        payload_length_counts=dict(sorted(lengths.items())),
        id_counts={f"{key:X}": value for key, value in sorted(ids.items())},
        equal_timestamp_rows=equal_times,
        adjacent_duplicate_physical_frames=adjacent_duplicates,
        clock_regressions=0,
        corrected_rows=0,
        physical_sequence_sha256=sequence.hexdigest(),
        content_sequence_sha256=content.hexdigest(),
        payload_length_basis="Exact serialized byte count; no independent DLC field",
    )


class PublisherObject(list):
    """JSON object occurrences, retaining duplicate keys and their order."""


def inspect_metadata(raw: bytes):
    """Read a derivative view with every comma edit and duplicate occurrence visible.

    Source bytes are never changed. Only commas immediately preceding an object
    or array close outside quoted strings may be omitted in the reader view.
    Decimal number tokens remain strings to avoid rounding epoch timestamps.
    This audit supplies no labels, missing intervals or endpoint approval.
    """
    quoted, escaped = False, False
    omitted = []
    for index, value in enumerate(raw):
        if quoted:
            if escaped:
                escaped = False
            elif value == ord("\\"):
                escaped = True
            elif value == ord('"'):
                quoted = False
        elif value == ord('"'):
            quoted = True
        elif value == ord(","):
            cursor = index + 1
            while cursor < len(raw) and raw[cursor] in b" \r\n\t":
                cursor += 1
            if cursor < len(raw) and raw[cursor] in b"}]":
                omitted.append(index)
    offsets = set(omitted)
    reader_view = bytes(value for i, value in enumerate(raw) if i not in offsets)
    objects = json.loads(
        reader_view, object_pairs_hook=PublisherObject, parse_float=str
    )
    duplicates = []

    def preserve(value, path):
        if isinstance(value, PublisherObject):
            counts = Counter(key for key, _ in value)
            duplicates.extend(
                dict(path=[*path, key], occurrences=count)
                for key, count in counts.items()
                if count > 1
            )
            return dict(
                object_pairs=[
                    [key, preserve(item, [*path, key])] for key, item in value
                ]
            )
        if isinstance(value, list):
            return [preserve(item, [*path, index]) for index, item in enumerate(value)]
        return value

    preserved = preserve(objects, [])
    return dict(
        status="audited_reader_view_not_label_or_acquisition_approval",
        original_sha256=hashlib.sha256(raw).hexdigest(),
        original_bytes=len(raw),
        omitted_trailing_comma_byte_offsets=omitted,
        reader_view_sha256=hashlib.sha256(reader_view).hexdigest(),
        duplicate_keys=duplicates,
        decimal_number_representation="Original decimal tokens as strings",
        document=preserved,
    )
