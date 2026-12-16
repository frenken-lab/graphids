"""Fail-closed coverage and identity checks for distributed checkpoint replay."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from graphids._fs import atomic_write_json
from graphids.artifacts import link
from graphids.comparison.reporting import summarize_replays


@pytest.fixture
def replay_study(tmp_path, monkeypatch):
    root = tmp_path / "study"
    root.mkdir()
    atomic_write_json(root / "study.json", {"synthetic": True})
    cfg = SimpleNamespace(methods=["histogram", "gru"], seeds=[42, 43])
    monkeypatch.setattr(
        "graphids.comparison.reporting.load_study", lambda *a, **kw: (cfg, None, {})
    )
    plan = root / "plan.txt"
    plan.write_text("Require exact scores; no tolerance changes.")
    implementation = root / "worker.py"
    implementation.write_text("# synthetic worker identity\n")
    receipts = []
    for method in cfg.methods:
        runs = []
        for seed in cfg.seeds:
            directory = root / f"{method}-seed{seed}"
            directory.mkdir()
            values = np.array([0.1, 0.5, 0.9], dtype=np.float32)
            np.save(directory / "scores.npy", values)
            artifact = link(directory / "scores.npy")
            atomic_write_json(
                directory / "score-index.json",
                dict(
                    records=[
                        dict(recording="r", row_start=0, count=3, artifact=artifact)
                    ]
                ),
            )
            (directory / "model.bin").write_bytes(b"synthetic checkpoint")
            model = link(directory / "model.bin")
            report = dict(
                status="complete",
                study=link(root / "study.json"),
                method=method,
                seed=seed,
                model=model,
                score_index=link(directory / "score-index.json"),
            )
            atomic_write_json(directory / "report.json", report)
            run = dict(
                status="passed",
                method=method,
                seed=seed,
                model=model,
                source_report=link(directory / "report.json"),
                records=[
                    dict(
                        recording="r",
                        frames=3,
                        score_artifact=artifact,
                        differing_score_values=0,
                        differing_source_threshold_decisions=0,
                        maximum_absolute_error=0.0,
                        replay_value_sha256=hashlib.sha256(values).hexdigest(),
                    )
                ],
            )
            atomic_write_json(directory / "replay.json", run)
            runs.append(link(directory / "replay.json"))
        path = root / f"{method}-replay.json"
        atomic_write_json(
            path,
            dict(
                status="partial_passed",
                study=link(root / "study.json"),
                declared_methods=cfg.methods,
                checked_methods=[method],
                target_predictions=0,
                plan=link(plan),
                implementation=link(implementation),
                runs=runs,
            ),
        )
        receipts.append(path)
    return root, receipts, tmp_path / "aggregate.json"


def test_distributed_replay_requires_exact_complete_cohort(replay_study):
    root, receipts, output = replay_study
    result = summarize_replays(root, receipts, output)
    assert result["status"] == "passed"
    assert len(result["runs"]) == 4
    assert result["target_predictions"] == 0
    with pytest.raises(FileExistsError):
        summarize_replays(root, receipts, output)


def test_missing_or_duplicate_worker_cannot_certify_study(replay_study):
    root, receipts, output = replay_study
    with pytest.raises(ValueError, match="complete declared method/seed"):
        summarize_replays(root, receipts[:1], output)
    with pytest.raises(ValueError, match="duplicate or undeclared"):
        summarize_replays(root, receipts + receipts[:1], output)
    assert not output.exists()


@pytest.mark.parametrize("defect", ["failed", "missing_seed", "different_plan"])
def test_invalid_worker_receipt_is_rejected(replay_study, defect):
    root, receipts, output = replay_study
    receipt = json.loads(receipts[1].read_text())
    if defect == "failed":
        receipt["status"] = "failed"
    elif defect == "missing_seed":
        receipt["runs"].pop()
    else:
        other = root / "other-plan.txt"
        other.write_text("A different acceptance criterion")
        receipt["plan"] = link(other)
    atomic_write_json(receipts[1], receipt)
    with pytest.raises(ValueError):
        summarize_replays(root, receipts, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "defect", ["different_values", "missing_rows", "decision_difference"]
)
def test_republished_run_cannot_hide_replay_discrepancy(replay_study, defect):
    root, receipts, output = replay_study
    receipt = json.loads(receipts[0].read_text())
    run_path = root / "histogram-seed42/replay.json"
    run = json.loads(run_path.read_text())
    if defect == "different_values":
        run["records"][0]["replay_value_sha256"] = "0" * 64
    elif defect == "missing_rows":
        run["records"][0]["frames"] = 2
    else:
        run["records"][0]["differing_source_threshold_decisions"] = 1
    atomic_write_json(run_path, run)
    receipt["runs"][0] = link(run_path)
    atomic_write_json(receipts[0], receipt)
    with pytest.raises(ValueError):
        summarize_replays(root, receipts, output)
    assert not output.exists()
