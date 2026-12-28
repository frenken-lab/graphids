"""Lossless recording/cache verification without rebuilding existing inputs."""

import hashlib
import json
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import numpy as np

from graphids._fs import file_hash
from graphids.data.recordings import iter_rows


def verify_recording(events, *, expected_recording=None, original_rows=None):
    """Compare every canonical row and optional publisher row with cached fields.

    ``original_rows`` yields the same physical fields as ``iter_rows``, using an
    independently read publisher serialization. Both streams must end exactly at
    the declared count. Errors use one-based physical row numbers. Existing
    successful receipt fields retain their definitions.
    """
    from graphids.data.events import COLUMNS

    rec = events.recording
    expected = expected_recording or rec
    identity = json.dumps(asdict(expected), sort_keys=True)
    if json.dumps(asdict(rec), sort_keys=True) != identity:
        raise ValueError(f"{rec.key}: cache recording metadata differs")
    expected_digest = hashlib.sha256(identity.encode()).hexdigest()
    if events.digest != expected_digest:
        raise ValueError(f"{rec.key}: cache metadata digest differs")
    if file_hash(Path(expected.path)) != expected.sha256:
        raise ValueError(f"{rec.key}: canonical file identity differs")
    arrays = events.arrays
    if set(arrays) != set(COLUMNS):
        raise ValueError(f"{rec.key}: cache fields differ")
    if type(events.count) is not int or events.count < 2:
        raise ValueError(f"{rec.key}: invalid cache count")
    for name, (dtype, tail) in COLUMNS.items():
        if arrays[name].shape != (events.count, *tail):
            raise ValueError(f"{rec.key}: {name} shape differs from declared coverage")
        if arrays[name].dtype != np.dtype(dtype):
            raise ValueError(f"{rec.key}: {name} dtype differs")

    def compare(rows, start, origin):
        times = np.array([r["time"] for r in rows], dtype=np.float64)
        ids = np.array([int(r["id"], 16) for r in rows], dtype=np.int64)
        lengths = np.array([len(r["data"]) for r in rows], dtype=np.int64)
        labels = np.array(
            [-1 if r["label"] is None else r["label"] for r in rows], dtype=np.int64
        )
        payload = np.zeros((len(rows), 8), dtype=np.uint8)
        for index, row in enumerate(rows):
            if lengths[index] > 8:
                raise ValueError(
                    f"{rec.key}: physical row {start + index + 1}: payload length exceeds 8"
                )
            payload[index, : lengths[index]] = np.frombuffer(row["data"], np.uint8)
        for name, values in zip(
            ("times", "ids", "lengths", "labels", "payload"),
            (times, ids, lengths, labels, payload),
            strict=True,
        ):
            different = arrays[name][start : start + len(rows)] != values
            if different.any():
                offset = np.flatnonzero(
                    different.any(axis=1) if different.ndim == 2 else different
                )[0]
                raise ValueError(
                    f"{rec.key}: physical row {start + int(offset) + 1}: {name} differs from {origin}"
                )
        return labels, times

    digest = hashlib.sha256()
    positives, unknown, tied = 0, 0, 0
    previous_time = None
    count = 0
    canonical = iter(iter_rows(expected))
    original = iter(original_rows) if original_rows is not None else None
    while rows := list(islice(canonical, 65536)):
        if count + len(rows) > events.count:
            raise ValueError(f"{rec.key}: canonical rows exceed cache coverage")
        labels, times = compare(rows, count, "canonical rows")
        if original is not None:
            publisher = list(islice(original, len(rows)))
            if len(publisher) != len(rows):
                raise ValueError(f"{rec.key}: publisher row coverage is short")
            compare(publisher, count, "publisher rows")
        positives += int((labels == 1).sum())
        unknown += int((labels < 0).sum())
        tied += int((times[1:] == times[:-1]).sum()) + int(previous_time == times[0])
        previous_time = times[-1]
        count += len(rows)
    if count != events.count:
        raise ValueError(f"{rec.key}: canonical row coverage is short")
    if original is not None and next(original, None) is not None:
        raise ValueError(f"{rec.key}: publisher rows exceed cache coverage")
    if file_hash(Path(expected.path)) != expected.sha256:
        raise ValueError(f"{rec.key}: canonical file changed during verification")
    for name, values in arrays.items():
        digest.update(name.encode())
        for lo in range(0, count, 65536):
            digest.update(values[lo : lo + 65536].tobytes())
    return dict(
        recording=events.recording.key,
        role=events.recording.role,
        vehicle=events.recording.vehicle,
        frames=count,
        positive_frames=positives,
        unknown_frames=unknown,
        equal_timestamp_successors=tied,
        input_sha256=events.recording.sha256,
        cache_fields_sha256=digest.hexdigest(),
        distinct_ids=len(np.unique(arrays["ids"])),
        status="complete",
        publisher_rows_checked=original is not None,
    )


def verify_events(config, output):
    import json
    from pathlib import Path

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.run import build_component

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(
        status="running",
        representation="can_event",
        source_only=True,
        records=[],
        trained=False,
        target_evaluated=False,
    )

    def persist():
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(output)

    persist()
    try:
        cfg = ExperimentConfig.from_yaml(config)
        dm = build_component(cfg.config["data"])
        dm.setup()
        result["source_manifest_digest"] = dm.manifest.digest
        for recording in dm.event_recordings.values():
            record = verify_recording(recording)
            result["records"].append(record)
            persist()
            print(
                f"Verified {record['recording']}: {record['frames']} frames", flush=True
            )
        result.update(
            status="complete", frames=sum(r["frames"] for r in result["records"])
        )
    except Exception as exc:
        result.update(status="incomplete", error=repr(exc))
        raise
    finally:
        persist()
    return result
