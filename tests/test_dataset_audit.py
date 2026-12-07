"""Selection explanations use metadata without opening unapproved traffic."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from graphids.data.dataset_audit import audit_datasets, identity
from graphids.data.recordings import CANRecordingManifest, Recording


@pytest.fixture
def inventory(tmp_path):
    raw = tmp_path / "raw"
    records = []
    for i, (dataset, key, role, vehicle) in enumerate(
        [
            ("set_01", "normal", "train_query", "source"),
            ("set_01", "attack", "train_query", "source"),
            ("set_01", "validation", "val_query", "source"),
            ("set_01", "reference", "train_reference", "source"),
            ("set_02", "reserved", "target_attack_test", "target"),
        ]
    ):
        path = raw / dataset / f"{key}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "Unapproved CSV bytes; this audit must never parse or hash them."
        )
        records.append(
            Recording(
                key=key,
                dataset=dataset,
                vehicle=vehicle,
                session=key,
                path=str(path),
                sha256=f"{i:064x}",
                role=role,
                verified_normal=key in ("normal", "reference"),
            )
        )
    hcrl = raw / "hcrl_ch"
    hcrl.mkdir()
    (hcrl / "unreviewed.csv").write_text(
        "Malformed clock, payload and labels remain unreviewed."
    )
    (hcrl / "alias.csv").symlink_to(raw / "set_01/normal.csv")
    (raw / "helper").mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            asdict(CANRecordingManifest(tuple(records), provenance_reviewed=True))
        )
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({name: {} for name in ("set_01", "set_02", "hcrl_ch", "set_04")})
    )
    base = tmp_path / "base.yml"
    base.write_text(
        yaml.safe_dump(
            dict(
                experiment_name="source",
                dataset="pooled_can",
                config=dict(
                    data=dict(
                        manifest_path=str(manifest),
                        datasets=["set_01"],
                        cache_root="/nonexistent/cache",
                    )
                ),
            )
        )
    )
    config = tmp_path / "config.yml"
    config.write_text(
        yaml.safe_dump(dict(extends="base.yml", experiment_name="prepared_core"))
    )
    return raw, registry, config, manifest


def forbid_csv_reads(monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path.suffix != ".csv", f"audit tried to read raw traffic: {path}"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)


def test_inherited_configuration_roles_aliases_and_unknown_reviews(
    inventory, tmp_path, monkeypatch
):
    raw, registry, config, _ = inventory
    forbid_csv_reads(monkeypatch)
    result = audit_datasets(config, raw, tmp_path / "out", registry_path=registry)
    assert len(result["scopes"]["prepared"]["configuration_chain"]) == 2
    assert result["counts"] == dict(
        registered_datasets=4, csv_paths=7, distinct_resolved_paths=6
    )
    datasets = {r["dataset"]: r for r in result["datasets"]}
    assert datasets["set_01"]["scopes"]["prepared"]["weight_training_recordings"] == 2
    assert datasets["set_01"]["scopes"]["prepared"]["validation_recordings"] == 1
    assert not datasets["set_04"]["present"]
    reserved = next(r for r in result["records"] if r["path"] == "set_02/reserved.csv")
    assert (
        reserved["scopes"]["prepared"]["bindings"][0]["selection"]["reason"]
        == "reserved_target_role"
    )
    reference = next(
        r for r in result["records"] if r["path"] == "set_01/reference.csv"
    )
    assert (
        reference["scopes"]["prepared"]["bindings"][0]["selection"]["reason"]
        == "reference_metadata_only"
    )
    hcrl = next(r for r in result["records"] if r["path"] == "hcrl_ch/unreviewed.csv")
    assert hcrl["existing_review"] is None and hcrl["unresolved"]
    assert hcrl["scopes"]["prepared"]["reason"] == "no_current_manifest_binding"
    assert (
        result["roles_changed"]
        is result["weight_training_executed"]
        is result["raw_payloads_or_predictions_read"]
        is False
    )
    assert result["evaluation_approvals_granted"] == 0
    assert result["unregistered_directories"][0]["path"] == str(raw / "helper")
    with pytest.raises(FileExistsError):
        audit_datasets(config, raw, tmp_path / "out", registry_path=registry)


def test_review_links_derived_input_and_preserves_pending_exclusions(
    inventory, tmp_path, monkeypatch
):
    raw, registry, config, manifest = inventory
    saved = json.loads(manifest.read_text())
    saved["records"][1]["path"] = str(tmp_path / "derived/attack.csv")
    saved["records"][1]["key"] = "source/attack"
    manifest.write_text(json.dumps(saved))
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            dict(
                assignments={
                    "set_01/attack.csv": dict(
                        vehicle="source",
                        role="train_query",
                        source_log="source/attack.log",
                    )
                },
                excluded_pending_derivation_review=dict(
                    reason="upstream derivation unresolved",
                    recordings={"hcrl_ch/unreviewed.csv": {}},
                ),
            )
        )
    )
    prior = tmp_path / "inventory.json"
    prior.write_text(
        json.dumps(
            dict(
                records=[
                    dict(
                        path="set_01/normal.csv",
                        aliases=["set_01/normal.csv", "hcrl_ch/alias.csv"],
                        sha256="a" * 64,
                        group="known_reuse",
                        status="prior_use",
                        vehicle="source",
                    )
                ]
            )
        )
    )
    forbid_csv_reads(monkeypatch)
    result = audit_datasets(
        config,
        raw,
        tmp_path / "out",
        reviews=[identity(review)],
        inventory=identity(prior),
        registry_path=registry,
    )
    attack = next(r for r in result["records"] if r["path"] == "set_01/attack.csv")
    assert attack["scopes"]["prepared"]["bindings"][0]["path"].endswith(
        "derived/attack.csv"
    )
    assert attack["scopes"]["prepared"]["bindings"][0][
        "assignment_evidence"
    ] == identity(review)
    alias = next(r for r in result["records"] if r["path"] == "hcrl_ch/alias.csv")
    assert alias["existing_review"]["group"] == "known_reuse"
    pending = next(
        r for r in result["records"] if r["path"] == "hcrl_ch/unreviewed.csv"
    )
    assert (
        pending["pending_derivation_review"]["reason"]
        == "upstream derivation unresolved"
    )
    with pytest.raises(ValueError, match="hash differs"):
        audit_datasets(
            config,
            raw,
            tmp_path / "bad",
            reviews=[dict(path=str(review), sha256="0" * 64)],
            registry_path=registry,
        )
    assert not (tmp_path / "bad").exists()


def test_historical_scope_is_separate_and_invalid_inputs_fail_before_publication(
    inventory, tmp_path
):
    raw, registry, config, manifest = inventory
    from graphids.detection.source import checkpoint_manifest
    from graphids.exp.config import load_experiment_yaml

    system = tmp_path / "system.json"
    historical = tmp_path / "historical.yml"
    historical.write_text(
        yaml.safe_dump(dict(extends="base.yml", experiment_name="historical_objective"))
    )
    system.write_text(
        json.dumps(
            dict(
                classifier=dict(configuration=identity(historical)),
                source_manifest_digest=checkpoint_manifest(
                    load_experiment_yaml(historical)
                ).digest,
            )
        )
    )
    result = audit_datasets(
        config,
        raw,
        tmp_path / "out",
        system=system,
        system_sha256=identity(system)["sha256"],
        registry_path=registry,
    )
    assert result["scopes"]["prepared"]["experiment"] == "prepared_core"
    assert result["scopes"]["historical"]["experiment"] == "historical_objective"
    assert result["configured_datasets_differ"] is False
    with pytest.raises(ValueError, match="together"):
        audit_datasets(
            config, raw, tmp_path / "bad", system=system, registry_path=registry
        )
    manifest.unlink()
    with pytest.raises(FileNotFoundError):
        audit_datasets(config, raw, tmp_path / "missing", registry_path=registry)
    assert not (tmp_path / "missing").exists()
