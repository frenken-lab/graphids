"""Compatibility boundaries and shared publication behavior after consolidation."""

import ast
import importlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from graphids.detection import Evidence, Policy, profiles
from graphids.detection.source import load_source, normal_threshold, publish_artifacts


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("graphids.detection_profiles", "fit_payload_profiles"),
        ("graphids.detection_context", "context_scores"),
        ("graphids.detection_calibration", "normalize_scores"),
        ("graphids.detection_parallel", "ParallelGapStream"),
    ],
)
def test_legacy_profile_imports_are_the_canonical_objects(module, symbol):
    assert getattr(importlib.import_module(module), symbol) is getattr(profiles, symbol)
    policy = Policy()
    with pytest.raises(FrozenInstanceError):
        policy.allowed_fp = 1
    with pytest.raises(FrozenInstanceError):
        Evidence(np.zeros(1), np.ones(1, bool)).score = np.ones(1)


@pytest.mark.parametrize(
    "command",
    [
        "report",
        "refinement",
        "additive",
        "context",
        "calibration",
        "diagnostics",
        "retention",
        "bundle",
        "evaluate",
    ],
)
def test_legacy_command_help_remains_available(command, monkeypatch, capsys):
    module = importlib.import_module("scripts.event_detection_" + command)
    monkeypatch.setattr("sys.argv", ["command", "--help"])
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert caught.value.code == 0
    assert "--output" in capsys.readouterr().out


def test_normal_threshold_counts_supported_normal_rows_and_no_second_budget():
    score = Evidence(np.array([100, 999, 500, 2]), np.array([True, False, True, True]))
    normal = np.array([True, True, False, True])
    assert normal_threshold(score, normal) == np.nextafter(100.0, np.inf)
    with pytest.raises(ValueError, match="source query roles"):
        load_source({}, roles=("target_attack_test",))


def test_publication_does_not_hash_its_own_index_and_library_avoids_driver_imports(
    tmp_path,
):
    (tmp_path / "data.json").write_text("{}")
    publish_artifacts(tmp_path)
    first = json.loads((tmp_path / "artifact-sha256.json").read_text())
    publish_artifacts(tmp_path)
    assert json.loads((tmp_path / "artifact-sha256.json").read_text()) == first
    assert set(first) == {"data.json"}
    for path in (Path(__file__).parents[1] / "graphids/detection").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("scripts.event_detection"), (
                    path
                )
