"""Compare independent detector evidence on reused source validation in CPU Slurm.

No training, target scoring, or automatic promotion. Writes only a new directory.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from graphids.artifacts import link
from graphids.detection import PRIMARY_RATE, Policy, ranking_report, study
from graphids.detection_io import (
    flatten,
    read_saved_evidence,
    save_decisions,
    save_evidence,
    save_normal_profiles,
    statistical_evidence,
    write_json,
)
from graphids.detection_profiles import fit_controls, fit_payload_profiles
from graphids.metrics import frame_metrics
from scripts.event_quality_suite import verify
from scripts.event_repeat_report import checkpoint_manifest, source_caches
from scripts.event_suite_report import suite_report


def selected_suite(root, head):
    """Bind the original per-head earliest AP winner to a saved checkpoint."""
    import torch

    verify(root)
    result = suite_report(root / "suite.json", phase="candidate")
    if result["status"] != "complete" or len(result["arms"]) != 1:
        raise ValueError("one complete candidate suite required")
    run = result["arms"][0]
    if not run[f"{head}_trained"]:
        raise ValueError(f"untrained {head} head")
    config = yaml.safe_load(Path(run["config"]).read_text())
    metric = f"{head}_frame_ap"
    best = max(run["learning_curve"], key=lambda r: r["metrics"][metric])
    directory = (
        Path(run["run_dir"]) / "artifacts" / f"val-events-epoch{best['epoch']:04d}"
    )
    checkpoints = []
    manifest = checkpoint_manifest(config)
    for path in sorted((Path(run["run_dir"]) / "checkpoints").rglob("*.ckpt")):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["epoch"] != best["epoch"]:
            continue
        if saved["event_input_contract"]["source_manifest_digest"] != manifest.digest:
            raise ValueError("checkpoint source identity differs")
        identity = link(path)
        sidecar = path.with_suffix(path.suffix + ".sha256")
        if sidecar.read_text().strip() != identity["sha256"]:
            raise ValueError("checkpoint SHA sidecar differs")
        checkpoints.append(
            identity
            | dict(
                epoch=best["epoch"],
                source_manifest_digest=manifest.digest,
                configuration=link(run["config"]),
            )
        )
    if not checkpoints:
        raise ValueError("missing originally selected checkpoint")
    files = [link(root / "suite.json"), link(directory / "index.json")]
    index = json.loads((directory / "index.json").read_text())
    if "storage" in index:
        files.append(link(directory / index["storage"]["file"]))
    else:
        files.extend(
            link(directory / f"{i:08d}.npz") for i in range(len(index["chunks"]))
        )
    return config, manifest, directory, checkpoints[0], best["metrics"], files


def detection_report(suite, output, *, comparators=None):
    from graphids.data.events import EventRecording

    started = time.perf_counter()
    config, manifest, directory, checkpoint, expected, inputs = selected_suite(
        suite, "classification"
    )
    source = source_caches(config)
    data = config["config"]["data"]
    events = {
        key: EventRecording(
            Path(data["cache_root"]) / f"event-v1-{r['digest']}", local_context=True
        )
        for key, r in source.items()
    }
    records = {key: e for key, e in events.items() if e.recording.role == "val_query"}
    output.mkdir(parents=True, exist_ok=False)
    scratch = output / "scores"
    scratch.mkdir()
    classifier = read_saved_evidence(directory, records, "classification", scratch)
    reproduced = frame_metrics(
        np.concatenate([e.score for e in classifier.values()]),
        np.concatenate([e.arrays["labels"] for e in records.values()]),
        threshold=0.5,
    )
    for name, value in reproduced.items():
        if expected.get(f"classification_{name}") != value:
            raise ValueError(f"saved classifier metrics differ: {name}")
    timing = fit_controls(events.values())
    payload = (
        fit_payload_profiles(events.values())
        if any(
            e.recording.role == "train_query"
            and e.recording.verified_normal
            and e.recording.payload_length_verified
            for e in events.values()
        )
        else {}
    )
    profiles = save_normal_profiles(output / "profiles", timing, payload)
    evidence = {
        key: dict(
            classifier=classifier[key], **statistical_evidence(e, timing, payload)
        )
        for key, e in records.items()
    }
    neural = {}
    for name, root in (comparators or {}).items():
        if not name.isidentifier() or name in next(iter(evidence.values())):
            raise ValueError("comparator name must be a unique identifier")
        _, other_manifest, other_directory, other_checkpoint, _, other_inputs = (
            selected_suite(root, "payload")
        )
        if other_manifest.digest != manifest.digest:
            raise ValueError("comparator training/selection cohort differs")
        subdir = scratch / name
        subdir.mkdir()
        scores = read_saved_evidence(other_directory, records, "payload", subdir)
        for key in records:
            evidence[key][name] = scores[key]
        neural[name] = other_checkpoint
        inputs.extend(other_inputs)
    evidence_index = save_evidence(output / "evidence", records, evidence)
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    families = np.concatenate(
        [
            np.full(e.count, source[key]["family"], dtype=object)
            for key, e in records.items()
        ]
    )
    report = study(scores, labels, families, vehicles, keys, normal)
    report["ranking"] = ranking_report(scores, labels, families, vehicles, keys)
    policies = {
        rate: Policy(**selection["policy"])
        for rate, selection in report["selected"].items()
    }
    save_decisions(output / "decisions", records, evidence, policies)
    write_json(output / "source-manifest.json", asdict(manifest))
    system = dict(
        schema_version=1,
        stage="source_diagnostic",
        classifier=checkpoint,
        neural=neural,
        profiles=profiles,
        source_manifest=link(output / "source-manifest.json"),
        source_manifest_digest=manifest.digest,
        policy=asdict(policies[str(PRIMARY_RATE)]),
        policy_selection="non-DoS TP; DoS floor; FP; component count; lexical ID",
        inputs=inputs,
        evidence=evidence_index,
    )
    system["comparisons"] = {
        "classifier_novelty" if r["policy"]["novelty"] else "classifier": r["policy"]
        for r in report["candidates"]
        if r["policy"]["rate"] == PRIMARY_RATE and r["policy"]["specialist"] is None
    }
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from scripts.event_model_gate import source_provenance

    git_head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    system["implementation"] = dict(
        git_head=git_head,
        source_hashes=link(output / "source-sha256.json"),
        dependencies=link(output / "dependency-versions.json"),
        working_tree_diff=link(output / "working-tree.diff"),
    )
    write_json(output / "system.json", system)
    exposure = {
        key: dict(
            frames=e.count,
            span_seconds=float(e.arrays["times"][-1] - e.arrays["times"][0]),
            verified_normal=e.recording.verified_normal,
        )
        for key, e in records.items()
    }
    report.update(
        status="complete",
        exposure=exposure,
        normal_exposure_hours=sum(
            r["span_seconds"] for r in exposure.values() if r["verified_normal"]
        )
        / 3600,
        system=link(output / "system.json"),
        runtime_seconds=time.perf_counter() - started,
        peak_host_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        timing_excludes_cached_neural_inference=True,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    write_json(output / "report.json", report)
    text = [
        "# Independent detector source comparison",
        "",
        report["interpretation"],
        "",
        "| Budget | Selected policy |",
        "| --- | --- |",
    ]
    text += [
        f"| {float(rate):.4%} | {value['identifier']} |"
        for rate, value in report["selected"].items()
    ]
    text += [
        "",
        "Full population breakdowns, component overlap, gained/lost detections and the evidence gate are in report.json. Frame counts are not merged alerts. Normal exposure uses summed recording spans before independent-acquisition confirmation.",
    ]
    (output / "report.md").write_text("\n".join(text) + "\n")
    write_json(
        output / "artifact-sha256.json",
        {
            str(p.relative_to(output)): link(p)["sha256"]
            for p in output.rglob("*")
            if p.is_file()
        },
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument(
        "--comparator", action="append", default=[], metavar="NAME=SUITE"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run the source comparison inside a CPU Slurm allocation")
    comparators = {}
    for value in args.comparator:
        name, root = value.split("=", 1)
        if name in comparators:
            raise ValueError("duplicate comparator")
        comparators[name] = Path(root).resolve()
    report = detection_report(
        args.suite.resolve(), args.output.resolve(), comparators=comparators
    )
    print(json.dumps(dict(status=report["status"], system=report["system"])))


if __name__ == "__main__":
    main()
