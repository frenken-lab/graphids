import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from graphids.cli.app import app
from graphids.exp.config import ExperimentConfig, RunConfig, load_experiment_yaml
from graphids.exp.records import write_config


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value))
    return path


def test_relative_inheritance_preserves_placeholders_and_replaces_values(tmp_path):
    write(
        tmp_path / "base.yml",
        {
            "experiment_name": "base",
            "dataset": "set_01",
            "config": {
                "trainer": {"max_epochs": 3, "plugins": ["old"]},
                "compile": {"backend": "inductor"},
                "callbacks": {
                    "last": {
                        "class_path": "module.Callback",
                        "init_args": {"dirpath": "{run_dir}/checkpoints"},
                    }
                },
            },
        },
    )
    write(
        tmp_path / "nested/parent.yml",
        {"extends": "../base.yml", "config": {"trainer": {"max_epochs": 2}}},
    )
    path = write(
        tmp_path / "leaf.yml",
        {
            "extends": "nested/parent.yml",
            "experiment_name": "leaf",
            "config": {"trainer": {"plugins": []}, "compile": None},
        },
    )
    expanded = load_experiment_yaml(path)
    assert "extends" not in expanded
    assert expanded["config"]["trainer"] == {"max_epochs": 2, "plugins": []}
    assert expanded["config"]["compile"] is None
    assert (
        expanded["config"]["callbacks"]["last"]["init_args"]["dirpath"]
        == "{run_dir}/checkpoints"
    )
    experiment = ExperimentConfig.from_yaml(path)
    run = experiment.build_run(run_dir=tmp_path / "output")
    assert run.payload.callbacks["last"]["init_args"]["dirpath"] == str(
        tmp_path / "output/checkpoints"
    )
    assert (
        RunConfig.model_validate(yaml.safe_load(write_config(run).read_text())) == run
    )
    expanded_path = write(tmp_path / "standalone.yml", expanded)
    assert ExperimentConfig.from_yaml(expanded_path) == experiment


def test_component_change_discards_inherited_arguments(tmp_path):
    base = {
        "data": {"type": "old", "obsolete": 1},
        "model": {"class_path": "old.Model", "obsolete": 1},
    }
    replacement = {
        "data": {"type": "new", "hidden": 8},
        "model": {"class_path": "new.Model", "hidden": 8},
    }
    write(tmp_path / "base.yml", {"config": base})
    path = write(tmp_path / "leaf.yml", {"extends": "base.yml", "config": replacement})
    assert load_experiment_yaml(path)["config"] == replacement


def test_inheritance_errors_identify_the_source_files(tmp_path):
    a = write(tmp_path / "a.yml", {"extends": "b.yml"})
    b = write(tmp_path / "b.yml", {"extends": "a.yml"})
    with pytest.raises(ValueError, match="inheritance cycle") as exc:
        load_experiment_yaml(a)
    assert str(a) in str(exc.value) and str(b) in str(exc.value)
    b.unlink()
    with pytest.raises(FileNotFoundError) as exc:
        load_experiment_yaml(a)
    assert str(a) in str(exc.value) and str(b) in str(exc.value)


@pytest.mark.parametrize(
    ("component", "overrides", "error"),
    [
        ("model", {"width": 0}, "width"),
        ("model", {"execution_mode": "classifier_only"}, "objective weights 1/0"),
        (
            "data",
            {"representation_cfg": {"kind": "can_event", "schema_version": 1}},
            "must match top-level",
        ),
        ("trainer", {"devices": 2}, "one device and one node"),
        ("trainer", {"num_nodes": 2}, "one device and one node"),
        ("resources", {"gpus_per_worker": 2}, "at most one GPU"),
    ],
)
def test_config_inspection_rejects_invalid_launch_settings(
    tmp_path, component, overrides, error
):
    settings = {
        "experiment_name": "inspection",
        "dataset": "fixture",
        "config": {
            "model": {"type": "event_graph_mamba"},
            "data": {
                "type": "can_event_dm",
                "manifest_path": "unopened-manifest.json",
                "datasets": ["fixture"],
                "cache_root": "unopened-cache",
            },
            "trainer": {},
        },
        "resources": {},
    }
    target = (
        settings["resources"]
        if component == "resources"
        else settings["config"][component]
    )
    target.update(overrides)
    path = write(tmp_path / "invalid.yml", settings)

    result = CliRunner().invoke(app, ["exp", "config", str(path)])

    assert result.exit_code != 0
    assert error in str(result.exception)
    assert not result.stdout


def test_config_inspection_keeps_custom_specs_lazy_and_output_unresolved(
    monkeypatch, tmp_path
):
    run_root = tmp_path / "uncreated-runs"
    monkeypatch.setenv("GRAPHIDS_RUN_ROOT", str(run_root))
    path = write(
        tmp_path / "custom.yml",
        {
            "experiment_name": "custom",
            "dataset": "fixture",
            "git_sha": "fixture",
            "config": {
                "model": {
                    "class_path": "unavailable.Model",
                    "init_args": {"width": 0},
                },
                "data": {"class_path": "unavailable.Data"},
                "callbacks": {
                    "checkpoint": {
                        "class_path": "unavailable.Callback",
                        "init_args": {"dirpath": "{run_dir}/checkpoints"},
                    }
                },
            },
        },
    )
    expected = ExperimentConfig.from_yaml(path).model_dump(mode="json")

    result = CliRunner().invoke(app, ["exp", "config", str(path)])

    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout) == expected
    assert not run_root.exists()


def test_all_experiment_leaves_pass_inspection_with_the_same_output():
    paths = [
        p for p in Path("configs/experiments").rglob("*.yml") if "_base" not in p.parts
    ]
    assert paths
    for path in paths:
        experiment = ExperimentConfig.from_yaml(path)
        result = CliRunner().invoke(app, ["exp", "config", str(path)])
        assert result.exit_code == 0, result.exception
        assert json.loads(result.stdout) == experiment.model_dump(mode="json")
