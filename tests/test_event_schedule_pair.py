"""Pair orchestration preserves accepted jobs and requires complete observation logs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import event_schedule_pair as pair


def test_pair_submission_dependencies_and_partial_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(pair, "verify", lambda root: None)
    path = tmp_path / "pair.json"
    initial = dict(
        status="prepared",
        gate=dict(script="gate.sbatch"),
        arms={
            arm: dict(training_job=dict(script=f"{arm}.sbatch")) for arm in pair.ARMS
        },
        comparison=dict(script="report.sbatch"),
    )
    for arm in pair.ARMS:
        (tmp_path / arm).mkdir()
        (tmp_path / arm / "suite.json").write_text(
            json.dumps(dict(status="prepared", training_jobs=[], gates=[], reports=[]))
        )
    path.write_text(json.dumps(initial))
    submitted = []

    def queue(script, dependency=None):
        submitted.append((script, dependency))
        if script == "interleaved.sbatch":
            raise RuntimeError("scheduler unavailable")
        return SimpleNamespace(job_id=str(len(submitted)), command=["sbatch", script])

    monkeypatch.setattr(pair, "submit_script", queue)
    with pytest.raises(RuntimeError, match="scheduler unavailable"):
        pair.submit(tmp_path)
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "submission_incomplete"
    assert receipt["gate"]["job_id"] == "1"
    assert receipt["arms"]["recording"]["training_job"]["job_id"] == "2"
    with pytest.raises(ValueError, match="partially submitted"):
        pair.submit(tmp_path)
    assert len(submitted) == 3

    path.write_text(json.dumps(initial))
    submitted.clear()

    def queue_success(script, dependency=None):
        submitted.append((script, dependency))
        return SimpleNamespace(job_id=str(len(submitted)), command=["sbatch", script])

    monkeypatch.setattr(pair, "submit_script", queue_success)
    result = pair.submit(tmp_path)
    assert submitted == [
        ("gate.sbatch", None),
        ("recording.sbatch", "afterok:1"),
        ("interleaved.sbatch", "afterok:1"),
        ("report.sbatch", "afterany:2:3"),
    ]
    assert result["status"] == "submitted"
    assert result["comparison"]["job_id"] == "4"
    for arm in pair.ARMS:
        suite = json.loads((tmp_path / arm / "suite.json").read_text())
        assert suite["gates"][0]["job_id"] == "1"
        assert not suite["reports"]


def test_pair_preparation_shares_source_and_preserves_yaml(tmp_path, monkeypatch):
    import subprocess
    from dataclasses import asdict

    import yaml

    from graphids.exp.config import ExperimentConfig
    from tests.event_fixtures import schedule_dm

    dm = schedule_dm(tmp_path)
    Path(dm.manifest_path).write_text(json.dumps(asdict(dm.manifest)))
    presets = tmp_path / "configs/experiments"
    presets.mkdir(parents=True)
    template = ExperimentConfig.from_yaml(
        "configs/experiments/graph_mamba_events_schedule_recording.yml"
    ).model_dump(mode="json")
    template["seed"] = 71
    template["config"]["data"].update(
        manifest_path=dm.manifest_path,
        datasets=dm.datasets,
        cache_root=str(dm.cache_root),
        chunk_events=2,
        effective_batch_events=4,
        max_microbatch_events=4,
        num_workers=0,
    )
    template["config"]["trainer"].update(min_epochs=2, max_epochs=2)
    template["config"]["model"].update(positive_weight=1.5, payload_weight=0.5)
    for arm in pair.ARMS:
        template["experiment_name"] = arm
        template["config"]["data"]["training_schedule"] = arm
        (presets / f"graph_mamba_events_schedule_{arm}.yml").write_text(
            yaml.safe_dump(template)
        )
    monkeypatch.setattr(pair, "PROJECT_ROOT", tmp_path)
    # This test also runs inside a Git-free frozen gate checkout.
    repo = tmp_path / "runtime"
    (repo / "graphids/exp").mkdir(parents=True)
    (repo / "graphids/exp/run.py").write_text("version = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repo,
        check=True,
    )
    monkeypatch.setattr(pair.quality, "PROJECT_ROOT", repo)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    original = pair.quality.snapshot_source
    snapshots = []

    def snapshot(destination, **kwargs):
        snapshots.append(destination)
        return original(destination, **kwargs)

    monkeypatch.setattr(pair.quality, "snapshot_source", snapshot)
    root = tmp_path / "study"
    result = pair.prepare(root)
    assert snapshots == [root / "source"]
    assert result["status"] == "prepared"
    protocol = json.loads((root / "protocol.json").read_text())
    assert protocol["seed"] == 71 and protocol["epochs"] == 2
    for arm in pair.ARMS:
        assert (root / arm / "source").resolve() == root / "source"
        assert (root / arm / "candidate-gate").resolve() == root / "candidate-gate"
        suite = json.loads((root / arm / "suite.json").read_text())
        assert not suite["gates"] and not suite["reports"]
        cfg = yaml.safe_load(Path(suite["training_jobs"][0]["config"]).read_text())
        assert cfg["seed"] == 71
        assert cfg["config"]["model"]["positive_weight"] == 1.5
        assert cfg["config"]["model"]["payload_weight"] == 0.5
        assert cfg["config"]["data"]["chunk_events"] == 2
        assert "--run-dir" in Path(suite["training_jobs"][0]["script"]).read_text()
        with pytest.raises(ValueError, match="through their study"):
            pair.quality.submit(root / arm)
    gate = Path(result["gate"]["script"]).read_text()
    for arm in pair.ARMS:
        assert result["arms"][arm]["training_job"]["config"] in gate
    report = Path(result["comparison"]["script"]).read_text()
    assert "--clusters=ascend" in report and "--gres" not in report
    pair.verify(root)
    (root / "source/graphids/exp/run.py").write_text("tampered")
    with pytest.raises(ValueError, match="frozen suite file changed"):
        pair.verify(root)


def test_shared_gate_runs_tests_once_and_checks_each_config(tmp_path, monkeypatch):
    import sys

    from scripts import event_model_gate as gate

    calls, configs = [], []
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--mode",
            "gpu",
            "--output",
            str(tmp_path),
            "--config",
            "a.yml",
            "b.yml",
        ],
    )
    monkeypatch.setattr(
        gate.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    monkeypatch.setattr(gate, "benchmark_options", lambda args, config: {})
    monkeypatch.setattr(
        gate,
        "benchmark",
        lambda config, output, **kwargs: configs.append(("benchmark", config)),
    )
    monkeypatch.setattr(
        gate,
        "public_smoke",
        lambda output, selected_config: configs.append(("smoke", selected_config)),
    )
    gate.main()
    assert len(calls) == 1 and "pytest" in calls[0]
    assert configs == [
        ("benchmark", "a.yml"),
        ("smoke", "a.yml"),
        ("benchmark", "b.yml"),
        ("smoke", "b.yml"),
    ]
    assert json.loads((tmp_path / "gate.json").read_text())["status"] == "passed"


def test_gradient_report_rejects_missing_or_reordered_optimizer_steps(tmp_path):
    directory = tmp_path / ".graphids"
    directory.mkdir()
    (directory / "objective-gradient-metadata.json").write_text(
        json.dumps(dict(initial_state_sha256="a" * 64))
    )
    rows = [
        dict(
            optimizer_step=i + 1,
            epoch=i // 2 + 1,
            payload_targets=1,
            shared_cosine=-0.5 if i == 0 else 0.5,
        )
        for i in range(4)
    ]
    log = directory / "objective-gradients.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = pair.gradient_report(tmp_path, epochs=2, steps=2)
    assert result["joint_gradient_observations"] == 4
    assert result["conflicting_joint_observations"] == 1
    log.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
    with pytest.raises(ValueError, match="missing or duplicate"):
        pair.gradient_report(tmp_path, epochs=2, steps=2)
