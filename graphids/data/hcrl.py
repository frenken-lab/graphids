"""Parse original HCRL Car-Hacking frames without padding or interval labels."""

from __future__ import annotations

import csv
import json
import re
from decimal import Decimal

NORMAL_LINE = re.compile(
    r"Timestamp:\s*(\S+)\s+ID:\s*([0-9a-fA-F]+)\s+\S+\s+DLC:\s*([0-8])\s*(.*)"
)


def original_rows(handle, *, normal):
    """Yield canonical CSV fields with DLC-exact bytes and publisher T/R labels.

    Clock repair, if explicitly declared by an ingestion study, belongs to the
    caller and must retain a physical-row audit. This parser never sorts rows.
    """
    rows = handle if normal else csv.reader(handle)
    for number, raw in enumerate(rows, 1):
        try:
            if normal:
                match = NORMAL_LINE.fullmatch(raw.strip())
                if match is None:
                    raise ValueError("invalid ambient text frame")
                timestamp, arb, dlc, payload = match.groups()
                dlc, fields, label = int(dlc), payload.split(), 0
            else:
                timestamp, arb, length, *rest = [x.strip() for x in raw]
                dlc = int(length)
                if not 0 <= dlc <= 8 or len(rest) != dlc + 1:
                    raise ValueError("DLC must match physical payload fields plus flag")
                *fields, flag = rest
                if flag not in ("T", "R"):
                    raise ValueError("explicit publisher T/R flag required")
                label = int(flag == "T")
            if not Decimal(timestamp).is_finite():
                raise ValueError("nonfinite timestamp")
            if not 0 <= int(arb, 16) < 2**29 or len(fields) != dlc:
                raise ValueError("invalid classic-CAN ID or DLC")
            if any(re.fullmatch(r"[0-9a-fA-F]{2}", x) is None for x in fields):
                raise ValueError("each payload field must contain exactly one byte")
            yield dict(
                timestamp=timestamp,
                arbitration_id=f"{int(arb, 16):X}",
                data_field="".join(fields).upper(),
                attack=label,
            )
        except (ValueError, ArithmeticError) as error:
            raise ValueError(f"original HCRL row {number}: {error}") from error


def write_capture(handle, destination, *, normal, clock_bound=Decimal("0")):
    """Write all original rows with an explicit bounded prefix-max clock audit."""
    if clock_bound < 0 or not clock_bound.is_finite():
        raise ValueError("finite nonnegative clock bound required")
    audit = destination.with_suffix(".clock.jsonl")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or audit.exists():
        raise FileExistsError(destination)
    maximum, changed, largest = Decimal("-Infinity"), 0, Decimal("0")
    count, positives, first = 0, 0, None
    try:
        with destination.open("x", newline="") as out, audit.open("x") as log:
            writer = csv.DictWriter(
                out, fieldnames=("timestamp", "arbitration_id", "data_field", "attack")
            )
            writer.writeheader()
            for number, row in enumerate(original_rows(handle, normal=normal), 1):
                original = Decimal(row["timestamp"])
                effective = max(maximum, original)
                delta = effective - original
                if delta > clock_bound:
                    raise ValueError(
                        f"clock defect exceeds declared bound at physical row {number}"
                    )
                if delta:
                    log.write(
                        json.dumps(
                            dict(
                                row=number,
                                original=str(original),
                                effective=str(effective),
                                delta_seconds=str(delta),
                            )
                        )
                        + "\n"
                    )
                    changed += 1
                    largest = max(largest, delta)
                    row["timestamp"] = str(effective)
                first = effective if first is None else first
                maximum = effective
                count += 1
                positives += row["attack"]
                writer.writerow(row)
            if count < 2 or maximum <= first:
                raise ValueError("insufficient capture exposure")
    except Exception:
        destination.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        raise
    return dict(
        count=count,
        positives=positives,
        first=str(first),
        last=str(maximum),
        corrected_rows=changed,
        maximum_correction_seconds=str(largest),
        clock_bound_seconds=str(clock_bound),
        clock_audit=str(audit),
    )
