"""Hash-bound profiles, evidence and exact row-aligned decisions."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids._fs import atomic_write_json, file_hash
from graphids.detection.core import Evidence, apply_policy
from graphids.evaluation import iter_score_chunks, score_heads


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def link(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_hash(path))


def verify_link(entry):
    path = Path(entry["path"])
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"artifact hash differs: {path}")
    return path


def write_json(path, value):
    atomic_write_json(Path(path), value, allow_nan=False)


def save_normal_profiles(directory, timing, payload):
    from graphids.detection.profiles import save_profiles

    directory.mkdir()
    summaries = save_profiles(payload, directory)
    for summary in summaries.values():
        summary["artifact"] = link(directory / summary["file"])
    path = directory / "profiles.json"
    write_json(path, dict(timing=timing, payload=summaries))
    return link(path)


def load_normal_profiles(entry):
    path = verify_link(entry)
    index = json.loads(path.read_text())
    payload = {}
    for vehicle, summary in index["payload"].items():
        with np.load(verify_link(summary["artifact"]), allow_pickle=False) as arrays:
            payload[vehicle] = {name: arrays[name] for name in arrays.files}
    return index["timing"], payload


def statistical_evidence(events, timing, payload):
    from graphids.detection.profiles import control_scores, payload_scores

    values = control_scores(events, timing)
    result = dict(
        novelty=Evidence(values["id_novelty"], values["id_novelty_supported"]),
        gap=Evidence(values["gap"], values["gap_supported"]),
    )
    values = payload_scores(events, payload)
    result.update(
        {
            name: Evidence(values[name], values["byte_supported"])
            for name in ("byte_marginal", "byte_transition")
        }
    )
    return result


def read_saved_evidence(directory, records, head, output):
    """Read retained scores into disk mappings; validate every physical row."""
    if head not in score_heads(json.loads((directory / "index.json").read_text())):
        raise ValueError("requested score head is unavailable")
    result, coverage = {}, {}
    for number, (key, events) in enumerate(records.items()):
        score = np.lib.format.open_memmap(
            output / f"{head}-{number:03d}.npy",
            mode="w+",
            dtype="float64",
            shape=(events.count,),
        )
        score[:] = 0
        support = (
            np.ones(events.count, bool)
            if head == "classification"
            else np.zeros(events.count, bool)
        )
        result[key] = Evidence(score, support)
    for chunk, values in iter_score_chunks(directory):
        key, start, count = chunk["recording"], chunk["row_start"], chunk["count"]
        if key not in records or start != coverage.get(key, 0):
            raise ValueError("missing/duplicate/unexpected prediction rows")
        events = records[key]
        stop = start + count
        if stop > events.count or chunk["source_digest"] != events.digest:
            raise ValueError("prediction source/count differs")
        expected = np.column_stack(
            [events.arrays[name][start:stop] for name in ("times", "ids", "labels")]
        )
        if not np.array_equal(values[:, :3], expected):
            raise ValueError("prediction timestamps/IDs/labels differ")
        if head == "payload":
            supported = (
                events.arrays["lengths"][start:stop] > 0
            ) & events.recording.payload_length_verified
            if not np.array_equal(values[:, 5], supported):
                raise ValueError("payload support differs")
            result[key].supported[start:stop] = supported
            data = values[:, 4]
        else:
            data = values[:, 3]
            if ((data < 0) | (data > 1)).any():
                raise ValueError("invalid classifier probability")
        if not np.isfinite(data).all():
            raise ValueError("nonfinite saved evidence")
        result[key].score[start:stop] = data
        coverage[key] = stop
    if coverage != {key: events.count for key, events in records.items()}:
        raise ValueError("incomplete prediction coverage")
    return result


def save_evidence(directory, records, evidence):
    """Publish one sidecar per recording/component without changing EventScores."""
    directory.mkdir()
    entries = []
    for number, (key, events) in enumerate(records.items()):
        components = {}
        for name, component in evidence[key].items():
            path = directory / f"{number:03d}-{name}.npy"
            values = np.lib.format.open_memmap(
                path, mode="w+", dtype="float64", shape=(events.count, 2)
            )
            values[:, 0], values[:, 1] = component.score, component.supported
            values.flush()
            components[name] = link(path)
        entries.append(
            dict(
                recording=key,
                source_digest=events.digest,
                row_start=0,
                count=events.count,
                components=components,
            )
        )
    path = directory / "index.json"
    write_json(path, dict(schema_version=1, records=entries))
    return link(path)


def read_evidence(
    entry,
    records,
    *,
    required_components=("classifier", "novelty", "gap", "byte_transition"),
):
    """Validate frozen sidecars against exact source identities and row coverage."""
    index = json.loads(verify_link(entry).read_text())
    if index.get("schema_version") != 1:
        raise ValueError("unsupported evidence index")
    result = {}
    components = None
    for row in index["records"]:
        key = row["recording"]
        if key not in records or key in result:
            raise ValueError("duplicate/unexpected evidence recording")
        events = records[key]
        if (
            row["source_digest"] != events.digest
            or row["row_start"] != 0
            or row["count"] != events.count
        ):
            raise ValueError("evidence source/row coverage differs")
        if components is not None and set(row["components"]) != components:
            raise ValueError("evidence component sets differ")
        components = set(row["components"])
        if not set(required_components) <= components:
            raise ValueError("required evidence components missing")
        result[key] = {}
        for name, artifact in row["components"].items():
            values = np.load(verify_link(artifact), mmap_mode="r", allow_pickle=False)
            if (
                values.shape != (events.count, 2)
                or values.dtype != np.dtype("float64")
                or not np.isin(values[:, 1], [0, 1]).all()
            ):
                raise ValueError("invalid evidence shape/dtype/support")
            result[key][name] = Evidence(values[:, 0], values[:, 1].astype(bool))
    if set(result) != set(records):
        raise ValueError("incomplete evidence recording coverage")
    return result


def flatten(records, evidence):
    """Keep repeated strings as object references, not huge Unicode matrices."""
    components = set(next(iter(evidence.values())))
    if any(set(v) != components for v in evidence.values()):
        raise ValueError("recording component sets differ")
    scores = {
        name: Evidence(
            np.concatenate([evidence[k][name].score for k in records]),
            np.concatenate([evidence[k][name].supported for k in records]),
        )
        for name in sorted(components)
    }
    labels = np.concatenate([events.arrays["labels"] for events in records.values()])
    vehicles = np.concatenate(
        [np.full(e.count, e.recording.vehicle, dtype=object) for e in records.values()]
    )
    keys = np.concatenate(
        [np.full(e.count, k, dtype=object) for k, e in records.items()]
    )
    normal = np.concatenate(
        [np.full(e.count, e.recording.verified_normal, bool) for e in records.values()]
    )
    return scores, labels, vehicles, keys, normal


def save_decisions(directory, records, evidence, policies):
    directory.mkdir()
    entries = []
    for number, (name, policy) in enumerate(policies.items()):
        for recording_number, (key, events) in enumerate(records.items()):
            predicted, reasons = apply_policy(evidence[key], policy)
            names = ["decision", *reasons]
            path = directory / f"{number:02d}-{recording_number:03d}.npy"
            np.save(
                path,
                np.column_stack([predicted, *reasons.values()]),
                allow_pickle=False,
            )
            entries.append(
                dict(
                    policy=name,
                    recording=key,
                    source_digest=events.digest,
                    row_start=0,
                    count=events.count,
                    columns=names,
                    artifact=link(path),
                )
            )
    write_json(directory / "index.json", dict(schema_version=1, records=entries))


def source_recording_rows(manifest):
    return [asdict(r) for r in manifest.records]
