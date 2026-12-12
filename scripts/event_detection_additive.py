"""Replay the original selected detector plus the frozen missing-ID gap branch.

One fixed, source-only composition inside CPU Slurm. No fitting, threshold search,
neural inference, system export or policy promotion.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from graphids.artifacts import link, verify_link
from graphids.data.events import EventRecording
from graphids.detection import (
    PRIMARY_RATE,
    Policy,
    apply_policy,
    describe_policy,
    parallel_gap_evidence,
    population_masks,
)
from graphids.detection_diagnostics import retention_report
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


def verify_counts(actual, expected):
    """Frozen reference populations and decisions must reproduce exactly."""
    for axis in (
        "aggregate",
        "non_dos",
        "dos",
        "normal",
        "attack_recording_negatives",
        "by_family",
        "by_vehicle",
        "by_recording",
    ):
        left = actual[axis] if axis.startswith("by_") else {axis: actual[axis]}
        right = expected[axis] if axis.startswith("by_") else {axis: expected[axis]}
        if left.keys() != right.keys() or any(
            left[k][field] != right[k][field]
            for k in left
            for field in (
                "tp",
                "fp",
                "physical_rows",
                "positives",
                "negatives",
                "unknown",
            )
        ):
            raise ValueError(f"frozen reference counts differ: {axis}")


def additive_report(refinement_path, output, *, refinement_sha256, chunk_events=16384):
    started = time.perf_counter()
    if chunk_events < 1:
        raise ValueError("positive chunk size required")
    identity = dict(path=str(refinement_path.resolve()), sha256=refinement_sha256)
    refinement = json.loads(verify_link(identity).read_text())
    if (
        refinement.get("status") != "complete"
        or refinement["protocol"].get("post_hoc_source_analysis") is not True
        or refinement["protocol"].get("policy_promotion") is not False
    ):
        raise ValueError("complete unpromoted source refinement required")
    source_identity = refinement["protocol"]["source_report"]
    parent = json.loads(verify_link(source_identity).read_text())
    system_identity = refinement["protocol"]["parent_system"]
    system = json.loads(verify_link(system_identity).read_text())
    if (
        parent.get("status") != "complete"
        or parent["system"] != system_identity
        or system.get("stage") != "source_diagnostic"
        or refinement["parent_evidence"] != system["evidence"]
    ):
        raise ValueError("exact source-only parent report/system/evidence required")
    selected = parent["selected"][str(PRIMARY_RATE)]
    original = Policy(**selected["policy"])
    missing = Policy(**refinement["parallel_branch_calibration"]["gap_missing"])
    legacy_branch = Policy(**refinement["parallel_branch_calibration"]["gap"])
    if (
        not original.feasible
        or original.specialist != "gap"
        or not original.novelty
        or original.specialist_threshold is None
        or original.classifier_threshold is None
        or selected["identifier"] != original.identifier
        or system["policy"] != selected["policy"]
        or any(
            not branch.feasible
            or branch.specialist != name
            or branch.specialist_threshold is None
            or branch.fraction != 0
            or not branch.novelty
            or branch.rate != original.rate
            or branch.normal_frames != original.normal_frames
            or branch.allowed_fp != original.allowed_fp
            for name, branch in (("gap_missing", missing), ("gap", legacy_branch))
        )
    ):
        raise ValueError("incompatible original selection or frozen gap branch")
    policies = [
        r
        for r in refinement["candidates"]
        if r["policy"]["rate"] == PRIMARY_RATE
        and r["policy"]["specialist"] == "gap_parallel"
    ]
    if len(policies) != 1:
        raise ValueError("one primary conservative parallel reference required")
    conservative = Policy(**policies[0]["policy"])
    if (
        not conservative.feasible
        or not conservative.novelty
        or conservative.fraction != 0
        or conservative.specialist_threshold is None
        or not 0 < conservative.specialist_threshold <= 1
        or conservative.classifier_threshold != missing.classifier_threshold
        or legacy_branch.classifier_threshold != missing.classifier_threshold
    ):
        raise ValueError("incompatible conservative parallel reference")
    expected_original = next(
        r
        for r in parent["candidates"]
        if r["identifier"] == original.identifier
        and r["policy"]["rate"] == PRIMARY_RATE
    )
    if expected_original["policy"] != asdict(original):
        raise ValueError("selected policy differs from source candidate")
    combined = replace(original, specialist="gap_additive", specialist_threshold=1)
    extended = json.loads(
        verify_link(refinement["extended_timing_profiles"]).read_text()
    )
    spec = ParallelGapSpec(
        extended_profiles=refinement["extended_timing_profiles"],
        added_ids={
            v: p["timing_support_extension"]["added_ids"] for v, p in extended.items()
        },
        legacy_threshold=original.specialist_threshold,
        missing_threshold=missing.specialist_threshold,
    )
    legacy, _ = load_normal_profiles(system["profiles"])
    spec, extended = load_parallel(
        dict(parallel_gap=spec.model_dump(mode="json")), legacy
    )
    config = yaml.safe_load(
        verify_link(system["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
        raise ValueError("source configuration/manifest differs")
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source_report=source_identity,
        parent_system=system_identity,
        refinement=identity,
        rate=PRIMARY_RATE,
        original_policy=asdict(original),
        missing_branch=asdict(missing),
        composed_policy=asdict(combined),
        parallel_gap=spec.model_dump(mode="json"),
        chunk_events=chunk_events,
        hypothesis="OR the original selected detector with the existing missing-ID timing branch; retain every original alert",
        candidate_count=1,
        fitting=False,
        neural_inference=False,
        classifier="reuse frozen full-source classifier evidence",
        acceptance_constraints_adopted=False,
        post_hoc_source_analysis=True,
        independent_evaluation=False,
        policy_promotion=False,
        system_export=False,
    )
    # Record this adaptive source experiment before opening source caches/scores.
    write_json(output / "protocol.json", protocol)
    source = source_caches(config)
    records = {
        key: EventRecording(
            Path(config["config"]["data"]["cache_root"]) / f"event-v1-{row['digest']}",
            local_context=True,
        )
        for key, row in source.items()
        if row["recording"].role == "val_query"
    }
    original_evidence = read_evidence(system["evidence"], records)
    added = read_evidence(
        refinement["added_evidence"],
        records,
        required_components=("gap_missing", "gap_parallel"),
    )
    evidence, verification = {}, []
    normal_branch_support = 0
    for number, (key, events) in enumerate(records.items()):
        directory = output / f"stream-{number:03d}"
        directory.mkdir()
        actual = score_parallel(
            events, legacy, extended, spec, directory, chunk_events=chunk_events
        )
        for name, frozen in (
            ("gap", original_evidence[key]["gap"]),
            ("novelty", original_evidence[key]["novelty"]),
            ("gap_missing", added[key]["gap_missing"]),
        ):
            if not np.array_equal(
                actual[name].score, frozen.score
            ) or not np.array_equal(actual[name].supported, frozen.supported):
                raise ValueError(f"source streaming evidence differs: {key}/{name}")
        old_parallel = parallel_gap_evidence(
            actual["gap"],
            actual["gap_missing"],
            legacy_branch.specialist_threshold,
            missing.specialist_threshold,
        )
        if not np.array_equal(
            old_parallel.score, added[key]["gap_parallel"].score
        ) or not np.array_equal(
            old_parallel.supported, added[key]["gap_parallel"].supported
        ):
            raise ValueError("conservative parallel evidence differs")
        components = dict(
            classifier=original_evidence[key]["classifier"],
            novelty=actual["novelty"],
            gap=actual["gap"],
            gap_missing=actual["gap_missing"],
            gap_parallel=old_parallel,
            gap_additive=actual["gap_parallel"],
        )
        before = apply_policy(original_evidence[key], original)[0]
        after = apply_policy(components, combined)[0]
        branch = actual["gap_missing"].supported & (
            actual["gap_missing"].score >= missing.specialist_threshold
        )
        if not np.array_equal(after, before | branch):
            raise ValueError(
                "composed decision differs from frozen original OR missing branch"
            )
        if events.recording.verified_normal:
            if np.any(events.arrays["labels"] != 0) or branch.any():
                raise ValueError(
                    "missing branch adds alerts on verified-normal exposure"
                )
            normal_branch_support += int(actual["gap_missing"].supported.sum())
        verification.append(
            dict(
                recording=key,
                source_digest=events.digest,
                physical_rows=events.count,
                original_alerts=int(before.sum()),
                retained_alerts=int((before & after).sum()),
                lost_alerts=int((before & ~after).sum()),
                added_alerts=int((after & ~before).sum()),
            )
        )
        evidence[key] = components
    if normal_branch_support == 0:
        raise ValueError("missing branch lacks supported verified-normal exposure")
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    if int(normal.sum()) != original.normal_frames:
        raise ValueError("normal-validation exposure differs from original calibration")
    families = np.concatenate(
        [
            np.full(e.count, source[k]["family"], dtype=object)
            for k, e in records.items()
        ]
    )
    masks = population_masks(families, vehicles, keys)
    baseline = apply_policy(scores, original)[0]
    rows = [
        describe_policy(
            scores,
            p,
            labels,
            families,
            vehicles,
            keys,
            normal,
            baseline=baseline,
            masks=masks,
        )
        for p in (original, conservative, combined)
    ]
    verify_counts(rows[0], expected_original)
    verify_counts(rows[1], policies[0])
    if (
        rows[2]["normal"]["fp"] != original.achieved_fp
        or rows[2]["normal"]["fp"] > original.allowed_fp
    ):
        raise ValueError("composed policy differs from original normal-frame budget")
    retention = retention_report(rows[0], rows)
    if rows[2]["identifier"] not in retention["recording_retaining"]:
        raise ValueError("composed policy lost original recording TP counts")
    new_evidence = save_evidence(
        output / "added-evidence",
        records,
        {k: dict(gap_additive=e["gap_additive"]) for k, e in evidence.items()},
    )
    save_decisions(
        output / "decisions",
        records,
        evidence,
        {p.identifier: p for p in (original, conservative, combined)},
    )
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from scripts.event_model_gate import source_provenance

    head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    result = dict(
        status="complete",
        protocol=protocol,
        candidates=rows,
        retention=retention,
        verification=verification,
        source_frames_verified=len(labels),
        normal_missing_branch_supported_frames=normal_branch_support,
        added_evidence=new_evidence,
        parent_evidence=system["evidence"],
        refinement_evidence=refinement["added_evidence"],
        interpretation="Adaptive reused-source experiment. Original frame alerts are retained, including original false positives. No independent improvement, accepted operating point or executable system is established.",
        runtime_seconds=time.perf_counter() - started,
        provenance=dict(
            git_head=head,
            source_hashes=link(output / "source-sha256.json"),
            dependencies=link(output / "dependency-versions.json"),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        ),
    )
    write_json(output / "report.json", result)
    lines = [
        "# Original selected detector plus missing-ID timing",
        "",
        result["interpretation"],
        "",
        "| Policy | Non-DoS TP | All-negative FP | Normal FP | DoS TP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['identifier']} | {r['non_dos']['tp']} | {r['aggregate']['fp']} | {r['normal']['fp']} | {r['dos']['tp']} |"
        for r in rows
    ]
    lines += [
        "",
        "## Added alerts relative to original selection",
        "",
        "| Recording | Added TP | Added FP | Lost TP | Lost FP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {k} | {v['gained_tp']} | {v['gained_fp']} | {v['lost_tp']} | {v['lost_fp']} |"
        for k, v in rows[2]["by_recording"].items()
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    write_json(
        output / "artifact-sha256.json",
        {
            str(p.relative_to(output)): link(p)["sha256"]
            for p in output.rglob("*")
            if p.is_file()
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--refinement-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-events", type=int, default=16384)
    args = parser.parse_args()
    additive_report(
        args.refinement,
        args.output,
        refinement_sha256=args.refinement_sha256,
        chunk_events=args.chunk_events,
    )


if __name__ == "__main__":
    main()
