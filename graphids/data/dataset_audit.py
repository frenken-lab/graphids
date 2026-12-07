"""Metadata-only dataset selection audit; never ingest traffic or approve a split."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import yaml

from graphids._fs import atomic_write_json, file_hash
from graphids.data.recordings import CANRecordingManifest
from graphids.exp.config import ExperimentConfig
from graphids.paths import DATASET_REGISTRY_PATH


def identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_hash(path))


def read_bound(entry):
    path = Path(entry["path"])
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"audit evidence hash differs: {path}")
    return json.loads(path.read_text())


def configuration_scope(path):
    """Use the training config loader, hashing every inherited configuration."""
    path = Path(path).resolve()
    config = ExperimentConfig.from_yaml(path)
    data = config.config["data"]
    manifest_path = Path(data["manifest_path"]).resolve()
    manifest = CANRecordingManifest.load(manifest_path, verify_files=False)
    inputs, current = [], path
    while True:
        inputs.append(identity(current))
        document = yaml.safe_load(current.read_text())
        if "extends" not in document:
            break
        current = (current.parent / document["extends"]).resolve()
    selected = set(data["datasets"])
    records = [asdict(r) for r in manifest.records]
    return dict(
        configuration=identity(path),
        configuration_chain=inputs,
        experiment=config.experiment_name,
        dataset_label=config.dataset,
        datasets=list(data["datasets"]),
        manifest=identity(manifest_path),
        manifest_digest=manifest.digest,
        records=records,
        model=config.config.get("model", {}),
        source_role_counts=dict(
            Counter(
                r["role"]
                for r in records
                if r["dataset"] in selected and r["role"].startswith(("train_", "val_"))
            )
        ),
    )


def selection(rec, datasets):
    """Expose the existing loader's dataset and query-role gates verbatim."""
    configured = rec["dataset"] in datasets
    role = rec["role"]
    if role.startswith("target_"):
        reason = "reserved_target_role"
    elif not configured:
        reason = "dataset_not_selected"
    elif role == "train_query":
        reason = "training_input"
    elif role == "val_query":
        reason = "validation_only"
    else:
        reason = "reference_metadata_only"
    return dict(
        dataset_selected=configured,
        role=role,
        used_for_weight_training=configured and role == "train_query",
        used_for_validation=configured and role == "val_query",
        reason=reason,
    )


def _bindings(scope, reviews):
    """Link actual paths and explicitly reviewed raw-to-derived assignments.

    A filename alone never links records across datasets or vehicles. Review
    assignments bind dataset, declared vehicle, role and original source-log key.
    These links do not re-verify the contents of either raw or derived traffic.
    """
    physical, logical = {}, {}
    for rec in scope["records"]:
        row = rec | dict(selection=selection(rec, scope["datasets"]))
        physical.setdefault(str(Path(rec["path"]).resolve()), []).append(row)
        for evidence, review in reviews:
            for alias, assignment in review.get("assignments", {}).items():
                if (
                    assignment.get("source_log")
                    and alias.split("/")[0] == rec["dataset"]
                    and assignment.get("vehicle") == rec["vehicle"]
                    and assignment.get("role") == rec["role"]
                    and Path(assignment["source_log"]).stem == rec["key"].split("/")[-1]
                ):
                    logical.setdefault(alias, []).append(
                        row | dict(assignment_evidence=evidence)
                    )
    return physical, logical


def audit_datasets(
    config_path,
    raw_root,
    output,
    *,
    system=None,
    system_sha256=None,
    reviews=(),
    inventory=None,
    registry_path=DATASET_REGISTRY_PATH,
):
    """Inventory paths and existing metadata, without reading any raw CSV bytes."""
    if (system is None) != (system_sha256 is None):
        raise ValueError("frozen system and SHA256 must be supplied together")
    raw_root, output = Path(raw_root).resolve(), Path(output)
    registry_path = Path(registry_path)
    registry = json.loads(registry_path.read_text())
    scopes = dict(prepared=configuration_scope(config_path))
    frozen = None
    if system is not None:
        frozen = dict(path=str(Path(system).resolve()), sha256=system_sha256)
        saved = read_bound(frozen)
        configuration = saved["classifier"]["configuration"]
        if file_hash(Path(configuration["path"])) != configuration["sha256"]:
            raise ValueError("frozen classifier configuration hash differs")
        scopes["historical"] = configuration_scope(configuration["path"])
        from graphids.detection.source import checkpoint_manifest
        from graphids.exp.config import load_experiment_yaml

        if (
            checkpoint_manifest(load_experiment_yaml(configuration["path"])).digest
            != saved["source_manifest_digest"]
        ):
            raise ValueError("frozen source manifest identity differs")
    review_documents = [(entry, read_bound(entry)) for entry in reviews]
    inventory_document = read_bound(inventory) if inventory else {}
    known = {}
    for rec in inventory_document.get("records", []):
        for alias in set([rec["path"], *rec.get("aliases", [])]):
            if alias in known and known[alias] != rec:
                raise ValueError(f"ambiguous inventory alias: {alias}")
            known[alias] = rec
    scope_bindings = {
        name: _bindings(scope, review_documents) for name, scope in scopes.items()
    }
    for scope in scopes.values():
        for rec in scope["records"]:
            rec["selection"] = selection(rec, scope["datasets"])
    pending = {}
    for evidence, review in review_documents:
        exclusion = review.get("excluded_pending_derivation_review", {})
        for alias in exclusion.get("recordings", {}):
            pending[alias] = dict(reason=exclusion["reason"], evidence=evidence)
    records, datasets = [], []
    for name in registry:
        folder = raw_root / name
        paths = sorted(folder.rglob("*.csv")) if folder.is_dir() else []
        physical_paths = {str(p.resolve()) for p in paths}
        grouped = []
        for path in paths:
            alias = str(path.relative_to(raw_root))
            resolved = str(path.resolve())
            existing = known.get(alias)
            decisions = {}
            for label, (physical, logical) in scope_bindings.items():
                bound = physical.get(resolved, []) or logical.get(alias, [])
                decisions[label] = dict(
                    bindings=bound,
                    reason="manifest_binding"
                    if bound
                    else "no_current_manifest_binding",
                    dataset_selected=name in scopes[label]["datasets"],
                )
            row = dict(
                path=alias,
                resolved_path=resolved,
                bytes=path.stat().st_size,
                scopes=decisions,
                existing_review=(
                    {
                        k: existing[k]
                        for k in (
                            "sha256",
                            "vehicle",
                            "group",
                            "audit_group",
                            "status",
                            "review_disposition",
                            "group_reasons",
                        )
                        if k in existing
                    }
                    if existing
                    else None
                ),
                known_aliases=existing.get("aliases", []) if existing else [],
                pending_derivation_review=pending.get(alias),
                unresolved=[
                    "No new acquisition, ingestion, prior-use or independence review is performed."
                ],
            )
            if not existing:
                row["unresolved"].append(
                    "No supplied file-level provenance inventory entry; vehicle, reuse and ingestion status remain unreviewed."
                )
            records.append(row)
            grouped.append(row)
        per_scope = {}
        for label, scope in scopes.items():
            manifest_records = [r for r in scope["records"] if r["dataset"] == name]
            per_scope[label] = dict(
                dataset_selected=name in scope["datasets"],
                manifest_role_counts=dict(Counter(r["role"] for r in manifest_records)),
                weight_training_recordings=sum(
                    r["selection"]["used_for_weight_training"] for r in manifest_records
                ),
                validation_recordings=sum(
                    r["selection"]["used_for_validation"] for r in manifest_records
                ),
            )
        conclusions = []
        if not any(s["manifest_role_counts"] for s in per_scope.values()):
            conclusions.append(
                "Present in registry but absent from the reviewed event manifests."
                if paths
                else "Registered dataset has no local CSV paths."
            )
        if not per_scope["prepared"]["dataset_selected"]:
            conclusions.append(
                "The prepared configuration excludes this dataset by its explicit datasets list."
            )
        if any(
            r["role"].startswith("target_")
            for scope in scopes.values()
            for r in scope["records"]
            if r["dataset"] == name
        ):
            conclusions.append(
                "Existing manifest reserves recordings as target data; adding this dataset name alone cannot make target roles trainable."
            )
        # Preserve review wording and cite its evidence; do not infer vehicle from a folder.
        statements = [
            dict(statement=review[k], evidence=evidence)
            for evidence, review in review_documents
            for k in ("scope", "selection_basis", "target_evaluation", "limitations")
            if k in review
        ]
        datasets.append(
            dict(
                dataset=name,
                root=str(folder),
                resolved_root=str(folder.resolve()),
                present=folder.is_dir(),
                symlink=folder.is_symlink(),
                csv_paths=len(paths),
                distinct_resolved_paths=len(physical_paths),
                bytes=sum(r["bytes"] for r in grouped),
                scopes=per_scope,
                conclusions=conclusions,
                review_statements=statements,
                future_use_requirements=[
                    "Review actual vehicle/session identities, labels, payload lengths and clocks.",
                    "Close known acquisition/replay/alias reuse groups and disclose prior use.",
                    "Declare a new training/validation/evaluation protocol and reviewed manifest before changing roles.",
                ],
            )
        )
    registered_roots = {str((raw_root / n).resolve()) for n in registry}
    extras = []
    if raw_root.is_dir():
        for path in sorted(raw_root.iterdir()):
            if path.is_dir() and path.name not in registry:
                extras.append(
                    dict(
                        path=str(path),
                        resolved_path=str(path.resolve()),
                        contains_registered_roots=any(
                            Path(p).is_relative_to(path.resolve())
                            for p in registered_roots
                        ),
                        status="unregistered_directory_not_counted_as_a_dataset",
                    )
                )
    report = dict(
        schema_version=1,
        status="complete",
        raw_root=str(raw_root),
        registry=identity(registry_path),
        frozen_system=frozen,
        reviews=list(reviews),
        inventory=inventory,
        scopes=scopes,
        datasets=datasets,
        records=records,
        unregistered_directories=extras,
        counts=dict(
            registered_datasets=len(registry),
            csv_paths=len(records),
            distinct_resolved_paths=len({r["resolved_path"] for r in records}),
        ),
        configured_datasets_differ=(
            scopes["prepared"]["datasets"] != scopes["historical"]["datasets"]
        )
        if "historical" in scopes
        else None,
        weight_training_executed=False,
        raw_payloads_or_predictions_read=False,
        roles_changed=False,
        evaluation_approvals_granted=0,
        interpretation="Filesystem paths and reviewed metadata explain current selection. Path counts are not independent acquisition counts. Missing reviews do not establish incompatibility or independence; prior inspection limits untouched evaluation claims, not future training use.",
    )
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "report.json", report, allow_nan=False)
    lines = [
        "# Dataset selection audit",
        "",
        report["interpretation"],
        "",
        "The prepared configuration is not executed by this audit. Historical scope, when supplied, describes the frozen classifier actually used.",
        "",
        "| Dataset | CSV paths | Prepared training recordings | Historical training recordings | Prepared manifest roles |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for d in datasets:
        prepared = d["scopes"]["prepared"]
        historical = d["scopes"].get("historical")
        lines.append(
            f"| {d['dataset']} | {d['csv_paths']} | {prepared['weight_training_recordings']} | {historical['weight_training_recordings'] if historical else 'not supplied'} | {prepared['manifest_role_counts']} |"
        )
    for d in datasets:
        lines += ["", f"## {d['dataset']}", "", *d["conclusions"], ""]
        lines += ["Future use requires: " + " ".join(d["future_use_requirements"])]
    lines += ["", "## Recorded study scope and exclusions", ""]
    for evidence, review in review_documents:
        lines += [
            f"Evidence: `{evidence['path']}` (SHA256 `{evidence['sha256']}`).",
            "",
        ]
        for key in ("scope", "selection_basis", "target_evaluation", "limitations"):
            if key in review:
                lines += [f"{key}: {review[key]}", ""]
    lines += [
        "Per-file bindings, known aliases, pending derivation exclusions and unresolved reviews are in report.json."
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    atomic_write_json(
        output / "artifact-sha256.json",
        {p.name: file_hash(p) for p in output.iterdir() if p.is_file()},
        allow_nan=False,
    )
    return report
