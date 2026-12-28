"""Outcome-blind historical input declarations and evaluation activity."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from graphids._fs import atomic_write_json
from graphids.artifacts import link

DATA_KEYS = (
    "dataset",
    "dataset_key",
    "data.dataset",
    "representation_kind",
    "representation_digest",
    "vocab_scope",
    "window_size",
    "stride",
    "train_source_mode",
    "held_out_vehicle",
    "source_vehicle",
    "source_sets",
    "target_set",
    "calibration_set",
    "manifest_path",
    "recording_manifest",
    "split_manifest",
    "cache_dir",
    "cache_root",
)


def inspect_history(path):
    """Read data parameters and evaluation key names, including deleted runs."""
    path = Path(path).resolve()
    before = path.stat()
    runs = []
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        for uid, name, status, experiment in connection.execute(
            "SELECT r.run_uuid,r.name,r.status,e.name FROM runs r "
            "JOIN experiments e ON r.experiment_id=e.experiment_id"
        ):
            keys = sorted(
                row[0]
                for row in connection.execute(
                    "SELECT key FROM latest_metrics WHERE run_uuid=? "
                    "AND (key LIKE '%test%' OR key LIKE '%eval%')",
                    (uid,),
                )
            )
            placeholders = ",".join("?" for _ in DATA_KEYS)
            params = dict(
                connection.execute(
                    f"SELECT key,value FROM params WHERE run_uuid=? "
                    f"AND key IN ({placeholders})",
                    (uid, *DATA_KEYS),
                )
            )
            if keys or params:
                runs.append(
                    dict(
                        run_uuid=uid,
                        name=name,
                        status=status,
                        experiment=experiment,
                        evaluation_metric_keys=keys,
                        data_parameters=params,
                    )
                )
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("historical database changed during inspection")
    evaluated = [r for r in runs if r["evaluation_metric_keys"]]
    return dict(
        path=str(path),
        bytes=before.st_size,
        mtime_ns=before.st_mtime_ns,
        unchanged=True,
        runs=runs,
        evaluation_runs=len(evaluated),
        evaluation_by_experiment=dict(Counter(r["experiment"] for r in evaluated)),
        limit="Metric names establish activity, not exact row/file coverage.",
    )


def split_references(manifest):
    """Extract explicit identities only; ignore numeric summaries and outcomes."""
    references = []
    sources = manifest.get("source_manifests", {})
    for dataset, source in sources.items():
        for record in source.get("recordings", []):
            references.append(
                dict(
                    dataset=dataset,
                    source_file=record["source_file"],
                    sha256=record["sha256"],
                    role="source_" + record["split"],
                )
            )
    for field, dataset_field in (
        ("calibration_files", "calibration_set"),
        ("normal_test_files", "calibration_set"),
        ("target_files", "target_set"),
    ):
        for name in manifest.get(field, []):
            references.append(
                dict(
                    dataset=manifest[dataset_field],
                    source_file=name,
                    sha256=None,
                    role=field,
                )
            )
    return references


def inspect_cache(root):
    """Retained JSON and sidecar names suffice; derived tensors stay unopened."""
    root = Path(root).resolve()
    splits = []
    directories = []
    for path in sorted(root.rglob("split_manifest.json")):
        obj = json.loads(path.read_text())
        splits.append(
            dict(
                artifact=link(path),
                policy=obj.get("policy"),
                held_out_vehicle=obj.get("held_out_vehicle"),
                references=split_references(obj),
                limit="Declared prepared inputs; actual per-file scoring unresolved.",
            )
        )
    for path in sorted(root.rglob("cache_metadata.json")):
        obj = json.loads(path.read_text())
        directories.append(
            dict(
                artifact=link(path),
                dataset=path.relative_to(root).parts[0],
                representation=obj.get("representation_kind", "snapshot"),
                source_directories={
                    key: value["source_dirs"]
                    for key, value in obj.get("splits", {}).items()
                    if "source_dirs" in value
                },
                limit="Directory-level preparation does not bind individual files.",
            )
        )
    return dict(split_manifests=splits, directory_metadata=directories)


def project_inventory(inventory, cache):
    """Attach exact hash declarations and weaker path/directory references apart."""
    projected = []
    for original in inventory["records"]:
        row = dict(original)
        aliases = set(row["aliases"]) | {row["path"]}
        exact, path_only, directories = [], [], []
        for split in cache["split_manifests"]:
            for ref in split["references"]:
                reference = dict(manifest=split["artifact"], **ref)
                if ref["sha256"] == row["sha256"]:
                    exact.append(reference)
                elif f"{ref['dataset']}/{ref['source_file']}" in aliases:
                    # A hash mismatch is an unresolved version/identity problem.
                    path_only.append(reference)
        for entry in cache["directory_metadata"]:
            for role, names in entry["source_directories"].items():
                if any(
                    alias.startswith(f"{entry['dataset']}/{name}/")
                    for alias in aliases
                    for name in names
                ):
                    directories.append(dict(metadata=entry["artifact"], role=role))
        row.update(
            historical_exact_input_declarations=exact,
            historical_path_input_declarations=path_only,
            historical_directory_preparation=directories,
            historical_file_scoring_confirmed=False,
            approved_for_evaluation=False,
            untouched_certified=False,
        )
        projected.append(row)
    # Do not promote prior pending files or rewrite historical statuses merely
    # because a prepared input may never have reached an evaluator.
    return dict(
        status="review_required_no_approval",
        records=projected,
        counts=dict(
            recordings=len(projected),
            exact_input_declarations=sum(
                bool(r["historical_exact_input_declarations"]) for r in projected
            ),
            path_input_declarations=sum(
                bool(r["historical_path_input_declarations"]) for r in projected
            ),
            directory_preparation=sum(
                bool(r["historical_directory_preparation"]) for r in projected
            ),
            approved=0,
        ),
    )


def review_inputs(inventory_path, cache_root, database_paths, output, *, runner):
    """Publish a metadata-only review with entry-point and library identities."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run input review in a CPU Slurm allocation")
    output.mkdir(parents=True, exist_ok=False)
    cache = inspect_cache(cache_root)
    projection = project_inventory(json.loads(inventory_path.read_text()), cache)
    history = [inspect_history(p) for p in database_paths]
    atomic_write_json(output / "cache-inputs.json", cache)
    atomic_write_json(output / "inventory-projection.json", projection)
    atomic_write_json(output / "historical-metadata.json", dict(databases=history))
    report = dict(
        status="complete_metadata_review_no_evaluation_approval",
        created_at=datetime.now(UTC).isoformat(),
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        runner=link(runner),
        implementation=link(__file__),
        inventory=link(inventory_path),
        outputs={
            name: link(output / name)
            for name in (
                "cache-inputs.json",
                "inventory-projection.json",
                "historical-metadata.json",
            )
        },
        counts=projection["counts"],
        evaluation_runs=sum(h["evaluation_runs"] for h in history),
        approved_roster=[],
        requirements=[
            "Original acquisition and replay lineage, including all source roles",
            "File-bound historical scoring/inspection disclosure",
            "Independent normal calibration and normal/attack evaluation acquisitions",
            "Verified ingestion and hash-bound reviewer evidence",
        ],
    )
    atomic_write_json(output / "report.json", report)
    return report
