from __future__ import annotations

import pytest


@pytest.mark.gpu
@pytest.mark.slurm
def test_fresh_process_validates_cuda_backend_before_training():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from graphids.runtime_checks import assert_mamba_backend; assert_mamba_backend()",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_launch_run_executes_directly_and_returns_saved_summary(monkeypatch, tmp_path):
    from graphids.exp import run as runner
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.records import load_manifest

    calls = []

    def lightning(actual, **kwargs):
        calls.append(actual)
        return dict(stage="fit", trainer="Trainer", metrics={"val/ap": 0.75})

    monkeypatch.setenv("GRAPHIDS_MLFLOW_MODE", "offline")
    monkeypatch.setattr(runner, "run_lightning", lightning)
    run = RunConfig(name="direct", stage="fit", outputs=OutputConfig(run_dir=tmp_path))
    summary = runner.launch_run(run)
    assert calls == [run]
    assert summary.status == "finished"
    assert load_manifest(tmp_path).metrics == {"val/ap": 0.75}


def test_direct_fit_wires_components_compile_callbacks_and_seed(monkeypatch, tmp_path):
    """The direct runner retains compile, seed, resume, and checkpoint settings."""
    import sys
    import types

    from lightning.pytorch.callbacks import ModelCheckpoint

    from graphids.callbacks import MLflowSystemMetricsCallback
    from graphids.exp import run as runner

    captured = {}

    class DummyData:
        def setup(self, stage):
            captured["setup_stage"] = stage

    class DummyModel:
        def prepare_from_datamodule(self, data):
            captured["prepared_data"] = data

        def compile(self, **kwargs):
            captured["compile_kwargs"] = kwargs

    class DummyTrainer:
        def __init__(self, **kwargs):
            captured["trainer_kwargs"] = kwargs
            self.callback_metrics = {"quality": 0.75}
            self.global_step = 3

        def fit(self, model, datamodule, ckpt_path=None):
            captured["run"] = ("fit", model, datamodule, ckpt_path)

    data, model = DummyData(), DummyModel()
    checkpoint = ModelCheckpoint(dirpath=tmp_path)
    components = {"dummy_data": data, "dummy_model": model, "checkpoint": checkpoint}
    monkeypatch.setattr(
        runner, "build_component", lambda spec: components[spec["type"]]
    )
    lightning = types.ModuleType("lightning")
    pytorch = types.ModuleType("lightning.pytorch")
    pytorch.Trainer = DummyTrainer
    pytorch.callbacks = types.SimpleNamespace(ModelCheckpoint=ModelCheckpoint)
    pytorch.seed_everything = lambda seed, workers: captured.update(
        seed=seed, workers=workers
    )
    lightning.pytorch = pytorch
    monkeypatch.setitem(sys.modules, "lightning", lightning)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", pytorch)

    from graphids.exp.config import OutputConfig, RunConfig, RunPayload

    payload = {
        "data": {"type": "dummy_data"},
        "model": {"type": "dummy_model"},
        "trainer": {"max_epochs": 1, "accelerator": "cpu", "devices": 1},
        "callbacks": {"checkpoint": {"type": "checkpoint"}},
        "seed_everything": 7,
        "ckpt_path": "resume.ckpt",
        "compile": {"backend": "eager", "fullgraph": False},
    }
    result = runner.run_lightning(
        RunConfig(
            name="wiring",
            stage="fit",
            payload=RunPayload.model_validate(payload),
            outputs=OutputConfig(run_dir=tmp_path),
        ),
    )
    assert result == {
        "stage": "fit",
        "trainer": "DummyTrainer",
        "metrics": {"quality": 0.75},
    }
    assert captured["setup_stage"] is None
    assert captured["prepared_data"] is data
    assert captured["run"] == ("fit", model, data, "resume.ckpt")
    assert "logged" not in captured
    assert captured["seed"] == 7 and captured["workers"] is True
    assert captured["compile_kwargs"] == {"backend": "eager", "fullgraph": False}
    kwargs = captured["trainer_kwargs"]
    assert kwargs["logger"] is False
    assert not any(
        isinstance(cb, MLflowSystemMetricsCallback) for cb in kwargs["callbacks"]
    )
    assert kwargs["accelerator"] == "cpu" and kwargs["devices"] == 1
    assert kwargs["callbacks"] == [checkpoint]
    assert "strategy" not in kwargs and "plugins" not in kwargs


def test_execute_run_saves_one_authoritative_result(monkeypatch, tmp_path):
    from graphids.exp import run as runner
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.records import load_events, load_manifest
    from graphids.exp.tracking import load_ingest_payload

    run = RunConfig(
        name="one-result", stage="fit", outputs=OutputConfig(run_dir=tmp_path)
    )
    result = dict(stage="fit", trainer="fixture", metrics={"val/ap": 0.75})
    monkeypatch.setenv("GRAPHIDS_MLFLOW_MODE", "offline")
    monkeypatch.setattr(runner, "run_lightning", lambda actual, **kwargs: result)
    runner.execute_run(run)
    manifest = load_manifest(tmp_path)
    assert manifest.schema_version == 2
    assert manifest.status == "finished"
    assert manifest.metrics == {"val/ap": 0.75}
    assert manifest.result == {"stage": "fit", "trainer": "fixture"}
    assert [event.status for event in load_events(tmp_path)] == ["running", "finished"]
    assert not (tmp_path / ".graphids/mlflow_ingest.json").exists()
    assert load_ingest_payload(tmp_path)["metrics"] == manifest.metrics


@pytest.mark.parametrize("failure_at", ["logger", "lightning"])
def test_startup_and_training_errors_leave_failed_records(
    monkeypatch, tmp_path, failure_at
):
    from graphids.exp import run as runner
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.records import load_manifest
    from graphids.exp.tracking import load_ingest_payload

    error = RuntimeError(f"failure in {failure_at}")

    def broken(*args, **kwargs):
        raise error

    run = RunConfig(name="failed", stage="fit", outputs=OutputConfig(run_dir=tmp_path))
    monkeypatch.setenv(
        "GRAPHIDS_MLFLOW_MODE", "online" if failure_at == "logger" else "offline"
    )
    monkeypatch.setattr(
        runner, "make_logger" if failure_at == "logger" else "run_lightning", broken
    )
    with pytest.raises(RuntimeError) as caught:
        runner.execute_run(run)
    assert caught.value is error
    manifest = load_manifest(tmp_path)
    assert manifest.status == "failed"
    assert manifest.failure == f"RuntimeError: {error}"
    assert load_ingest_payload(tmp_path)["status"] == "FAILED"


def test_disabled_tracking_keeps_results_local(monkeypatch, tmp_path):
    mode = "disabled"
    from graphids.exp import run as runner
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.records import load_manifest
    from graphids.exp.tracking import discover_runs, ingest_many

    monkeypatch.setenv("GRAPHIDS_MLFLOW_MODE", mode)
    monkeypatch.setattr(
        runner, "run_lightning", lambda *args, **kwargs: {"metrics": {"ap": 0.5}}
    )
    run = RunConfig(
        name="local", stage="fit", outputs=OutputConfig(run_dir=tmp_path / "run")
    )
    runner.execute_run(run)
    assert load_manifest(run.outputs.run_dir).tracking_mode == "disabled"
    results = ingest_many(discover_runs(tmp_path))
    assert len(results) == 1
    assert results[0].status == "skipped"
    assert results[0].run_id is None
