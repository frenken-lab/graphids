from __future__ import annotations

import pytest


def test_frozen_source_retains_dirty_untracked_and_deleted_file_identity(tmp_path):
    """Later checkout edits cannot rewrite the code bound to an experiment."""
    import subprocess

    from graphids._fs import file_hash
    from graphids.exp.provenance import source_provenance
    from graphids.exp.slurm import snapshot_source

    source = tmp_path / "working checkout"
    package = source / "graphids"
    package.mkdir(parents=True)
    (package / "runtime.py").write_text("version = 1\n")
    (package / "removed.py").write_text("old = True\n")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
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
        cwd=source,
        check=True,
    )
    (package / "runtime.py").write_text("version = 2\n")
    (package / "untracked.py").write_text("new = True\n")
    (package / "removed.py").unlink()
    frozen = snapshot_source(tmp_path / "snapshot", source_root=source)
    head, diff, hashes = source_provenance(frozen.root)
    assert head == frozen.git_sha and diff.decode() == frozen.diff
    assert set(hashes) == {"graphids/runtime.py", "graphids/untracked.py"}
    assert not (frozen.root / "graphids/removed.py").exists()
    assert (frozen.root / "graphids/runtime.py").read_text() == "version = 2\n"
    (package / "runtime.py").write_text("version = 3\n")
    (package / "untracked.py").unlink()
    for name, expected in frozen.hashes.items():
        assert file_hash(frozen.root / name) == expected


@pytest.mark.parametrize("training_fails", [False, True])
def test_generated_launcher_runs_python_directly_and_propagates_failure(
    monkeypatch, tmp_path, training_fails
):
    import os
    import subprocess

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.slurm import build_experiment_job

    source = tmp_path / "source"
    scripts = source / "scripts/slurm"
    scripts.mkdir(parents=True)
    (scripts / "_preamble.sh").write_text(":\n")
    (scripts / "_epilog.sh").write_text('touch "$TEST_EPILOG"\n')
    commands = tmp_path / "bin"
    commands.mkdir()
    python = commands / "python"
    python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_ARGUMENTS"\nexit '
        + ("42" if training_fails else "0")
        + "\n"
    )
    python.chmod(0o755)
    monkeypatch.setenv("PATH", str(commands) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TEST_ARGUMENTS", str(tmp_path / "arguments"))
    monkeypatch.setenv("TEST_EPILOG", str(tmp_path / "epilog"))
    output = tmp_path / "output space"
    job = build_experiment_job(
        ExperimentConfig(experiment_name="startup", dataset="fixture"),
        source_root=source,
        log_dir=tmp_path / "logs",
        run_dir=output,
    )
    result = subprocess.run(
        ["bash"], input=job.script, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == (42 if training_fails else 0)
    assert (tmp_path / "arguments").read_text().splitlines() == [
        "-m",
        "graphids",
        "exp",
        "launch",
        str(job.config_path),
        "--run-dir",
        str(output),
    ]
    assert (tmp_path / "epilog").exists() is not training_fails
    assert "ray" not in job.script.lower() and "srun" not in job.script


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
    assert job.script.index("python check.py") < job.script.index(
        "python -m graphids exp launch"
    )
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
