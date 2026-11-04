from __future__ import annotations


def test_submission_freezes_expanded_yaml_and_dry_run_does_not_write(
    monkeypatch, tmp_path
):
    import subprocess

    import yaml

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.slurm import submit_experiment

    monkeypatch.setenv("GRAPHIDS_SLURM_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "123;ascend\n"
    )
    base = tmp_path / "base.yml"
    base.write_text("config:\n  trainer:\n    max_epochs: 3\n")
    leaf = tmp_path / "leaf.yml"
    leaf.write_text(
        "extends: base.yml\nexperiment_name: frozen\ndataset: set_01\ngit_sha: test\n"
    )
    cfg = ExperimentConfig.from_yaml(leaf)
    submit_experiment(cfg, dry_run=True)
    assert not (tmp_path / "logs").exists()
    result = submit_experiment(cfg)
    (snapshot,) = (tmp_path / "logs/scripts").glob("*.yml")
    assert str(snapshot) in result.script
    assert "extends" not in yaml.safe_load(snapshot.read_text())
    base.write_text("config:\n  trainer:\n    max_epochs: 99\n")
    assert ExperimentConfig.from_yaml(snapshot).config["trainer"]["max_epochs"] == 3
    submit_experiment(ExperimentConfig.from_yaml(leaf))
    assert len(list((tmp_path / "logs/scripts").glob("*.yml"))) == 2


def test_public_job_api_quotes_preflight_and_carries_dependencies(
    monkeypatch, tmp_path
):
    import subprocess

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.slurm import build_experiment_job, submit_script, write_job

    cfg = ExperimentConfig(experiment_name="preflight", dataset="fixture")
    root = tmp_path / "source space"
    root.mkdir()
    job = build_experiment_job(
        cfg,
        source_root=root,
        log_dir=tmp_path / "logs",
        preflight=[["python", "check.py", "literal; no shell"]],
        modules=["cuda/12.8.1"],
    )
    assert "python check.py 'literal; no shell'" in job.script
    assert job.script.index("python check.py") < job.script.index("ray start --head")
    subprocess.run(["bash", "-n"], input=job.script, text=True, check=True)
    write_job(job)
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "123;ascend\n"
    )
    result = submit_script(job.script_path, dependency="afterok:100:101")
    assert result.job_id == "123"
    assert "--dependency=afterok:100:101" in result.command


def test_unsupported_device_counts_are_rejected_before_writing(tmp_path):
    import pytest

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.slurm import submit_experiment

    cfg = ExperimentConfig(
        experiment_name="unsupported",
        dataset="fixture",
        config={"trainer": {"devices": 2}},
    )
    with pytest.raises(ValueError, match="one device"):
        submit_experiment(cfg, log_dir=tmp_path / "logs")
    assert not (tmp_path / "logs").exists()
