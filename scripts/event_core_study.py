"""Freeze the five missing graph/objective comparisons; never submit jobs.

Run preparation inside a CPU Slurm allocation. Existing joint and single-task
evidence is hashed, not modified. Every prepared fit retains its own CUDA gate.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import yaml

from graphids._fs import file_hash
from graphids.exp.config import ExperimentConfig
from graphids.paths import PROJECT_ROOT
from scripts.event_quality_suite import persist, prepare, verify


def prepare_study(root, evidence_root):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("prepare the study inside a CPU Slurm allocation")
    root, evidence_root = root.resolve(), evidence_root.resolve()
    if root.exists():
        raise FileExistsError(
            f"study already exists: {root}; inspect partial preparation"
        )
    publication = evidence_root / "event-publication-controls-20261123T171416Z"
    historical = [
        evidence_root / "event-payload-weight01-20261123T171416Z/weight-results.json",
        publication / "component-results.json",
        publication / "weight1-repeats/repeat-results.json",
        publication / "no-graph-repeats/repeat-results.json",
        evidence_root / "event-task-sharing-20261123T145455Z/task-sharing-results.json",
    ]
    for path in historical:
        if json.loads(path.read_text())["status"] != "complete":
            raise ValueError(f"historical evidence is incomplete: {path}")
    root.mkdir()
    (root / "presets").mkdir()
    protocol = dict(
        status="preparing",
        prepared_at=datetime.now(UTC).isoformat(),
        preparation_job=os.environ["SLURM_JOB_ID"],
        historical_reports={str(p): file_hash(p) for p in historical},
        selection="Earliest maximum aggregate validation classifier AP, separately per seed; every subgroup uses that epoch.",
        measurements=[
            "aggregate AP",
            "non-DoS AP",
            "family macro AP",
            "recording macro AP",
            "full curves",
            "last-20 mean/range",
            "adjacent-epoch changes",
            "training exposure/updates",
            "runtime",
            "peak memory",
            "allocated/trained parameters",
        ],
        interpretation="Descriptive component attribution on reused source selection. No independent-capture significance, calibration, target evaluation or detector promotion.",
        initialization="Verify common classifier tensors with explicit RNG in bounded parity. Core omits payload-head initialization draws; historical and new full-training RNG trajectories are not asserted identical.",
        historical_classifier_seed42=str(
            evidence_root / "event-task-sharing-20261123T145455Z/classification"
        ),
        historical_reuse="Seed 42 is a historical classifier-only anchor, not a fresh core replication. Implementation provenance must accompany factorial contrasts; fresh matched core/joint reruns are required before claiming implementation-controlled training effects.",
        submission_policy="Prepared only. No automatic full-fit submission; inspect existing receipts before any later launch.",
        suites=[],
    )
    persist(root / "study.json", protocol)
    preset = PROJECT_ROOT / "configs/experiments/graph_mamba_events_classifier_core.yml"
    for graph, seeds in ((True, (43, 44)), (False, (42, 43, 44))):
        for seed in seeds:
            name = f"classifier-core-{'graph' if graph else 'no-graph'}-seed{seed}"
            cfg = ExperimentConfig.from_yaml(preset).model_dump(mode="json")
            cfg["seed"], cfg["experiment_name"] = seed, name
            cfg["config"]["model"]["use_graph_context"] = graph
            path = root / "presets" / f"{name}.yml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            suite = prepare(root / name, path)
            protocol["suites"].append(
                dict(
                    root=suite["root"],
                    seed=seed,
                    graph=graph,
                    preset=str(path),
                    preset_sha256=file_hash(path),
                    suite_sha256=file_hash(Path(suite["root"]) / "suite.json"),
                    peak_prediction_bytes=suite["expected_prediction_bytes"],
                    requested_gpu_hours=3,
                )
            )
            persist(root / "study.json", protocol)
    protocol.update(
        status="prepared",
        requested_gpu_hours=15,
        total_peak_prediction_bytes=sum(
            s["peak_prediction_bytes"] for s in protocol["suites"]
        ),
        resource_estimate="Five single-A100 fits, each 3h allocation, 64 GiB RAM; gates/report jobs separate. Runtime estimate is unvalidated for the stripped core. Existing classifier fit took 1h31m; no speedup is assumed.",
    )
    persist(root / "study.json", protocol)
    verify_study(root)
    return protocol


def verify_study(root):
    protocol = json.loads((root / "study.json").read_text())
    if protocol["status"] != "prepared" or len(protocol["suites"]) != 5:
        raise ValueError("incomplete study preparation")
    for name, digest in protocol["historical_reports"].items():
        if file_hash(Path(name)) != digest:
            raise ValueError(f"historical report changed: {name}")
    for entry in protocol["suites"]:
        suite_root = Path(entry["root"])
        if (
            file_hash(Path(entry["preset"])) != entry["preset_sha256"]
            or file_hash(suite_root / "suite.json") != entry["suite_sha256"]
        ):
            raise ValueError("prepared study config or receipt changed")
        suite = json.loads((suite_root / "suite.json").read_text())
        if suite["status"] != "prepared" or any(
            "job_id" in j for j in suite["training_jobs"]
        ):
            raise ValueError("study contains submitted full fits")
        verify(suite_root)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=Path("/fs/ess/PAS1266/graphids/dev/rf15/experimentruns"),
    )
    args = parser.parse_args()
    result = (
        prepare_study(args.root, args.evidence_root)
        if args.command == "prepare"
        else verify_study(args.root)
    )
    print(
        json.dumps(
            dict(
                status=result["status"],
                root=str(args.root),
                suites=len(result["suites"]),
            )
        )
    )


if __name__ == "__main__":
    main()
