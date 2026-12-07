"""Shared source identity, recording loading and study publication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from graphids._fs import file_hash
from graphids.data.recordings import CANRecordingManifest
from graphids.detection.artifacts import link, verify_link, write_json
from graphids.detection.core import Policy


@dataclass(frozen=True)
class AdditiveSource:
    system: dict
    policy: Policy
    payload: dict
    config: dict


def additive_source(parent, *, base_policy=None):
    """Validate the source-only schema-3 parent and its frozen profile lineage."""
    from graphids.detection.artifacts import load_normal_profiles
    from graphids.detection.profiles import load_parallel, validate_additive

    system = json.loads(verify_link(parent["system"]).read_text())
    if (
        parent.get("status") != "complete"
        or system.get("stage") != "source_candidate"
        or system.get("schema_version") != 3
    ):
        raise ValueError("complete source-only additive candidate required")
    if parent["policy"] != system["policy"] or (
        base_policy is not None and base_policy != system["policy"]
    ):
        raise ValueError("frozen candidate report and base policies differ")
    policy = Policy(**system["policy"])
    timing, payload = load_normal_profiles(system["profiles"])
    spec, _ = load_parallel(system, timing)
    validate_additive(policy, Policy(**system["base_policy"]), spec)
    return AdditiveSource(system, policy, payload, source_configuration(system))


def source_configuration(system):
    """Resolve frozen metadata without opening recordings, caches or weights."""
    config = yaml.safe_load(
        verify_link(system["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
        raise ValueError("source configuration/manifest differs")
    return config


def load_source(config, *, roles=("train_query", "val_query")):
    """Load reviewed source caches in manifest order, never reserved targets.

    Hypothesis workflows publish their protocol before calling this function.
    Configuration and lineage validation remain a separate metadata-only phase.
    """
    from graphids.data.events import EventRecording

    if not set(roles) <= {"train_query", "val_query"}:
        raise ValueError("source loading requires source query roles")
    source = source_caches(config)
    root = Path(config["config"]["data"]["cache_root"])
    events = {
        key: EventRecording(root / f"event-v1-{row['digest']}", local_context=True)
        for key, row in source.items()
        if row["recording"].role in roles
    }
    return source, events


def source_families(records, source):
    """Build aligned reporting annotations, never score inputs."""
    return np.concatenate(
        [
            np.full(e.count, source[key]["family"], dtype=object)
            for key, e in records.items()
        ]
    )


def normal_threshold(component, normal):
    """One zero-allowance threshold using every supported verified-normal row."""
    from graphids.detection.core import classifier_threshold

    return classifier_threshold(component.score[normal & component.supported], 0)


def publish_provenance(output):
    """Capture implementation identity once, with the historical file contract."""
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from graphids.provenance import source_provenance

    head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    return head


def publish_artifacts(output):
    """Publish hashes last; an artifact index never includes itself."""
    write_json(
        output / "artifact-sha256.json",
        {
            str(p.relative_to(output)): link(p)["sha256"]
            for p in output.rglob("*")
            if p.is_file() and p != output / "artifact-sha256.json"
        },
    )


def checkpoint_manifest(config):
    """Match the datamodule's source-only checkpoint identity, including references."""
    data = config["config"]["data"]
    raw = CANRecordingManifest.load(data["manifest_path"], verify_files=False)
    return CANRecordingManifest(
        tuple(
            r
            for r in raw.records
            if r.role.startswith(("train_", "val_")) and r.dataset in data["datasets"]
        ),
        provenance_reviewed=True,
    )


def source_caches(config):
    data = config["config"]["data"]
    manifest_path = Path(data["manifest_path"])
    manifest = CANRecordingManifest.load(manifest_path, verify_files=False)
    families = json.loads(manifest_path.read_text())["attack_families"]
    result = {}
    for rec in manifest.records:
        if rec.dataset not in data["datasets"] or rec.role not in (
            "train_query",
            "val_query",
        ):
            continue
        if file_hash(Path(rec.path)) != rec.sha256:
            raise ValueError(f"source recording changed: {rec.key}")
        digest = hashlib.sha256(
            json.dumps(asdict(rec), sort_keys=True).encode()
        ).hexdigest()
        root = Path(data["cache_root"]) / f"event-v1-{digest}"
        metadata = json.loads((root / "metadata.json").read_text())
        # JSON represents interval tuples as lists.
        if metadata["digest"] != digest or metadata["recording"] != json.loads(
            json.dumps(asdict(rec))
        ):
            raise ValueError("source cache metadata differs")
        arrays = {
            name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("times", "ids", "labels", "lengths")
        }
        if any(len(a) != metadata["count"] for a in arrays.values()):
            raise ValueError("source cache is incomplete")
        times, labels = arrays["times"], arrays["labels"]
        if (
            not np.isfinite(times).all()
            or (np.diff(times) < 0).any()
            or not np.isin(labels, [-1, 0, 1]).all()
            or (rec.verified_normal and (labels != 0).any())
        ):
            raise ValueError("invalid source clocks/labels")
        result[rec.key] = dict(
            recording=rec, digest=digest, family=families[rec.key], arrays=arrays
        )
    return result


def verify_counts(actual, expected):
    """Frozen reference populations and decisions must reproduce exactly."""
    for axis in (
        "aggregate",
        "non_dos",
        "dos",
        "normal",
        "attack_recording_negatives",
        "by_family",
        "by_vehicle",
        "by_recording",
    ):
        left = actual[axis] if axis.startswith("by_") else {axis: actual[axis]}
        right = expected[axis] if axis.startswith("by_") else {axis: expected[axis]}
        if left.keys() != right.keys() or any(
            left[k][field] != right[k][field]
            for k in left
            for field in (
                "tp",
                "fp",
                "physical_rows",
                "positives",
                "negatives",
                "unknown",
            )
        ):
            raise ValueError(f"frozen reference counts differ: {axis}")
