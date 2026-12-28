"""CLI dispatch and protocol limits with numerical execution replaced by stubs."""

import json
import sys
from types import ModuleType

import pytest
from typer.testing import CliRunner

from graphids.cli.app import app
from graphids.comparison.methods import SourceMethod


@pytest.fixture
def execution_calls(monkeypatch):
    calls = {}

    def train(*args):
        calls["train"] = args
        return {"status": "complete"}

    def assess(*args, **kwargs):
        calls["assess"] = (args, kwargs)

    training = ModuleType("graphids.comparison.training")
    training.train = train
    assessment = ModuleType("graphids.comparison.assessment")
    assessment.assess = assess
    monkeypatch.setitem(sys.modules, training.__name__, training)
    monkeypatch.setitem(sys.modules, assessment.__name__, assessment)
    monkeypatch.setenv("SLURM_JOB_ID", "cli-dispatch-fixture")
    return calls


@pytest.mark.parametrize("method", SourceMethod)
def test_training_dispatches_every_declared_source_method(
    tmp_path, method, execution_calls
):
    root = tmp_path / "study"
    result = CliRunner().invoke(
        app,
        [
            "comparison",
            "train",
            str(root),
            "--method",
            method.value,
            "--seed",
            "43",
            "--device",
            "cuda",
        ],
    )

    assert result.exit_code == 0, result.exception
    assert execution_calls["train"] == (root, method.value, 43, "cuda")
    assert json.loads(result.stdout)["status"] == "complete"


def test_source_control_still_requires_an_allocation(
    monkeypatch, tmp_path, execution_calls
):
    monkeypatch.delenv("SLURM_JOB_ID")
    result = CliRunner().invoke(
        app,
        [
            "comparison",
            "train",
            str(tmp_path / "study"),
            "--method",
            "graph_mamba_no_graph",
        ],
    )

    assert result.exit_code != 0
    assert "Slurm allocation" in result.stderr
    assert not execution_calls


@pytest.mark.parametrize("method", ["histogram", "gru", "graph_mamba"])
def test_assessment_dispatches_the_original_three_methods(
    tmp_path, method, execution_calls
):
    root, roster, output = (
        tmp_path / name for name in ("study", "roster.json", "output")
    )
    result = CliRunner().invoke(
        app,
        [
            "comparison",
            "assess",
            str(root),
            "--method",
            method,
            "--roster",
            str(roster),
            "--output",
            str(output),
            "--mode",
            "frozen",
            "--axis",
            "vehicle",
        ],
    )

    assert result.exit_code == 0, result.exception
    assert execution_calls["assess"] == (
        (root, method, 42, roster, output, "frozen", "vehicle", None, "cpu"),
        {"execution_limits": None},
    )


@pytest.mark.parametrize(
    ("command", "method"),
    [("train", "unknown"), ("assess", "graph_mamba_no_graph")],
)
def test_unsupported_methods_fail_before_execution(
    tmp_path, command, method, execution_calls
):
    arguments = ["comparison", command, str(tmp_path / "study"), "--method", method]
    if command == "assess":
        arguments.extend(
            [
                "--roster",
                str(tmp_path / "roster.json"),
                "--output",
                str(tmp_path / "output"),
                "--mode",
                "frozen",
                "--axis",
                "vehicle",
            ]
        )
    result = CliRunner().invoke(app, arguments)

    assert result.exit_code != 0
    assert "Invalid value for '--method'" in result.stderr
    assert not execution_calls
