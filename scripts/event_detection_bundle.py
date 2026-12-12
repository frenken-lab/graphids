"""Verify and export a frozen parallel-gap research candidate inside Slurm.

Replays source statistical evidence and bounded classifier prefixes. Export is
for review and approved assessment; it does not promote or independently validate
the candidate and does not fit any thresholds or profiles.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from graphids.artifacts import link, verify_link
from graphids.data.events import EventRecording
from graphids.detection import PRIMARY_RATE, Policy, apply_policy, describe_policy
from graphids.detection_assessment import load_models, score_models, verify_system
from graphids.detection_io import (
    flatten,
    load_normal_profiles,
    read_evidence,
    save_decisions,
    save_evidence,
    write_json,
)
from graphids.detection_parallel import ParallelGapSpec, load_parallel, score_parallel
from scripts.event_repeat_report import checkpoint_manifest, source_caches


def export_bundle(
    refinement_path,
    output,
    *,
    refinement_sha256,
    device="cuda",
    chunk_events=16384,
    prefix_frames=128,
    additive_path=None,
    additive_sha256=None,
):
    if chunk_events < 1 or prefix_frames < 1:
        raise ValueError("positive chunk size and classifier prefix required")
    refinement_identity = dict(path=str(refinement_path), sha256=refinement_sha256)
    refinement = json.loads(verify_link(refinement_identity).read_text())
    if (
        refinement.get("status") != "complete"
        or refinement["protocol"].get("policy_promotion") is not False
    ):
        raise ValueError("complete unpromoted source refinement required")
    source_report = json.loads(
        verify_link(refinement["protocol"]["source_report"]).read_text()
    )
    parent_link = refinement["protocol"]["parent_system"]
    parent = json.loads(verify_link(parent_link).read_text())
    if (
        source_report.get("status") != "complete"
        or source_report["system"] != parent_link
        or parent.get("stage") != "source_diagnostic"
    ):
        raise ValueError("source-only parent report/system required")
    if (additive_path is None) != (additive_sha256 is None):
        raise ValueError("additive report and hash must be provided together")
    additive, additive_identity, base = None, None, None
    if additive_path is not None:
        additive_identity = dict(
            path=str(additive_path.resolve()), sha256=additive_sha256
        )
        additive = json.loads(verify_link(additive_identity).read_text())
        protocol = additive["protocol"]
        if (
            additive.get("status") != "complete"
            or protocol["refinement"] != refinement_identity
            or protocol["source_report"] != refinement["protocol"]["source_report"]
            or protocol["parent_system"] != parent_link
            or protocol["fitting"] is not False
            or protocol["post_hoc_source_analysis"] is not True
            or protocol["policy_promotion"] is not False
            or additive["parent_evidence"] != parent["evidence"]
            or additive["refinement_evidence"] != refinement["added_evidence"]
            or protocol["original_policy"] != parent["policy"]
        ):
            raise ValueError(
                "additive report must bind the exact original source composition"
            )
        base = Policy(**protocol["original_policy"])
    specialist = "gap_additive" if additive is not None else "gap_parallel"
    candidates = [
        r
        for r in (additive if additive is not None else refinement)["candidates"]
        if r["policy"]["specialist"] == specialist
        and r["policy"]["rate"] == PRIMARY_RATE
    ]
    if len(candidates) != 1:
        raise ValueError("one primary parallel candidate required")
    expected = candidates[0]
    policy = Policy(**expected["policy"])
    if (
        additive is not None
        and additive["protocol"]["composed_policy"] != expected["policy"]
    ):
        raise ValueError("additive policy differs from its frozen protocol")
    branches = refinement["parallel_branch_calibration"]
    for name in ("gap", "gap_missing"):
        branch = Policy(**branches[name])
        if (
            not branch.feasible
            or branch.fraction != 0
            or branch.rate != policy.rate
            or not branch.novelty
            or branch.classifier_threshold
            != parent["comparisons"]["classifier_novelty"]["classifier_threshold"]
            or branch.specialist != name
        ):
            raise ValueError("incompatible frozen branch calibration")
    extended = json.loads(
        verify_link(refinement["extended_timing_profiles"]).read_text()
    )
    config = yaml.safe_load(
        verify_link(parent["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != parent["source_manifest_digest"]:
        raise ValueError("source configuration/manifest differs")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "protocol.json",
        dict(
            refinement=refinement_identity,
            additive_report=additive_identity,
            parent_system=parent_link,
            chunk_events=chunk_events,
            prefix_frames_per_recording=prefix_frames,
            device=device,
            fitting=False,
            export_purpose="research candidate for review and approved assessment",
            independent_validation=False,
            policy_promotion=False,
        ),
    )
    write_json(output / "extended-timing-profiles.json", extended)
    spec = ParallelGapSpec(
        extended_profiles=link(output / "extended-timing-profiles.json"),
        added_ids={
            vehicle: p["timing_support_extension"]["added_ids"]
            for vehicle, p in extended.items()
        },
        legacy_threshold=base.specialist_threshold
        if base is not None
        else branches["gap"]["specialist_threshold"],
        missing_threshold=branches["gap_missing"]["specialist_threshold"],
    )
    system = parent | dict(
        schema_version=3 if base is not None else 2,
        stage="source_candidate",
        policy=asdict(policy),
        parallel_gap=spec.model_dump(mode="json"),
        parent_system=parent_link,
        source_refinement=refinement_identity,
        neural={},
        inputs=[
            *parent.get("inputs", []),
            refinement_identity,
            refinement["extended_timing_profiles"],
        ],
        policy_selection="Explicit parallel source prototype; acceptance constraints unset; no automatic promotion",
        comparisons=parent["comparisons"] | dict(legacy_gap=branches["gap"]),
    )
    if base is not None:
        system.update(
            base_policy=asdict(base),
            source_additive=additive_identity,
            comparisons=parent["comparisons"] | dict(original_gap=asdict(base)),
            policy_selection="Explicit additive research candidate; acceptance constraints unset; no automatic promotion",
        )
        system["inputs"].append(additive_identity)
    verify_system(system)
    legacy, _ = load_normal_profiles(system["profiles"])
    spec, extended = load_parallel(system, legacy)
    source = source_caches(config)
    records = {
        key: EventRecording(
            Path(config["config"]["data"]["cache_root"]) / f"event-v1-{row['digest']}",
            local_context=True,
        )
        for key, row in source.items()
        if row["recording"].role == "val_query"
    }
    original = read_evidence(parent["evidence"], records)
    added = read_evidence(
        refinement["added_evidence"],
        records,
        required_components=("gap_parallel", "gap_missing"),
    )
    combined = (
        read_evidence(
            additive["added_evidence"], records, required_components=(specialist,)
        )
        if additive is not None
        else added
    )
    models = load_models(system, policy, device)
    evidence, prefixes = {}, []
    import torch

    for number, (key, events) in enumerate(records.items()):
        directory = output / f"stream-{number:03d}"
        directory.mkdir()
        actual = score_parallel(
            events, legacy, extended, spec, directory, chunk_events=chunk_events
        )
        if base is not None:
            actual[specialist] = actual.pop("gap_parallel")
        for name, frozen in (
            ("gap", original[key]["gap"]),
            ("novelty", original[key]["novelty"]),
            ("gap_missing", added[key]["gap_missing"]),
            (specialist, combined[key][specialist]),
        ):
            if not np.array_equal(
                actual[name].score, frozen.score
            ) or not np.array_equal(actual[name].supported, frozen.supported):
                raise ValueError(f"source streaming evidence differs: {key}/{name}")
        actual["classifier"] = original[key]["classifier"]
        reference = original[key] | {specialist: combined[key][specialist]}
        predicted, _ = apply_policy(actual, policy)
        if not np.array_equal(predicted, apply_policy(reference, policy)[0]):
            raise ValueError("source candidate decisions differ")
        if base is not None and np.any(
            apply_policy(original[key], base)[0] & ~predicted
        ):
            raise ValueError("additive export lost an original frame alert")
        labels = events.arrays["labels"]
        counts = expected["by_recording"][key]
        if (
            events.count != counts["physical_rows"]
            or int((predicted & (labels == 1)).sum()) != counts["tp"]
            or int((predicted & (labels == 0)).sum()) != counts["fp"]
        ):
            raise ValueError("source candidate recording metrics differ")
        evidence[key] = actual
        limit = min(events.count, prefix_frames)
        prefix_dir = output / f"classifier-prefix-{number:03d}"
        prefix_dir.mkdir()
        streamed = score_models(
            models,
            events,
            prefix_dir,
            chunk_events=min(32, chunk_events),
            row_limit=limit,
        )["classifier"].score
        net = models["classifier"]
        buffers = {name: value.detach().clone() for name, value in net.named_buffers()}
        with torch.inference_mode():
            standalone, _ = net.stream(events.batch(0, limit).to(net.device))
        standalone = standalone["classification_logits"].sigmoid().cpu().numpy()
        np.testing.assert_allclose(streamed, standalone, rtol=1e-5, atol=1e-6)
        saved = original[key]["classifier"].score[:limit]
        np.testing.assert_allclose(streamed, saved, rtol=1e-5, atol=1e-6)
        if any(
            not torch.equal(value, buffers[name]) for name, value in net.named_buffers()
        ):
            raise ValueError("classifier prefix verification changed fitted buffers")
        prefixes.append(
            dict(
                recording=key,
                frames=limit,
                max_standalone_difference=float(np.max(np.abs(streamed - standalone))),
                max_saved_difference=float(np.max(np.abs(streamed - saved))),
            )
        )
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    families = np.concatenate(
        [
            np.full(e.count, source[key]["family"], dtype=object)
            for key, e in records.items()
        ]
    )
    report = describe_policy(scores, policy, labels, families, vehicles, keys, normal)
    for axis in ("aggregate", "non_dos", "dos", "normal"):
        if any(
            report[axis][k] != expected[axis][k]
            for k in ("tp", "fp", "positives", "negatives", "physical_rows")
        ):
            raise ValueError("source candidate aggregate metrics differ")
    if report["normal"]["fp"] > policy.allowed_fp:
        raise ValueError("source candidate exceeds normal-frame budget")
    if base is not None and report["normal"]["fp"] != base.achieved_fp:
        raise ValueError("additive export changed original normal-frame FP")
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from scripts.event_model_gate import source_provenance

    head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    system["implementation"] = dict(
        git_head=head,
        source_hashes=link(output / "source-sha256.json"),
        dependencies=link(output / "dependency-versions.json"),
        working_tree_diff=link(output / "working-tree.diff"),
    )
    system["evidence"] = save_evidence(output / "evidence", records, evidence)
    # Publish the executable candidate only after complete source and prefix checks.
    write_json(output / "system.json", system)
    report.update(
        status="complete",
        system=link(output / "system.json"),
        refinement=refinement_identity,
        additive_report=additive_identity,
        classifier_prefixes=prefixes,
        source_frames_verified=len(labels),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        policy_promotion=False,
        interpretation="Reused-source reproduction and bounded classifier verification; candidate export is not independent confirmation.",
    )
    save_decisions(
        output / "decisions", records, evidence, {"parallel_candidate": policy}
    )
    write_json(output / "report.json", report)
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
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--refinement-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-events", type=int, default=16384)
    parser.add_argument("--prefix-frames", type=int, default=128)
    parser.add_argument("--additive-report", type=Path)
    parser.add_argument("--additive-sha256")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source bundle verification inside a Slurm allocation")
    result = export_bundle(
        args.refinement.resolve(),
        args.output.resolve(),
        refinement_sha256=args.refinement_sha256,
        device=args.device,
        chunk_events=args.chunk_events,
        prefix_frames=args.prefix_frames,
        additive_path=args.additive_report,
        additive_sha256=args.additive_sha256,
    )
    print(json.dumps(dict(status=result["status"], system=result["system"])))


if __name__ == "__main__":
    main()
