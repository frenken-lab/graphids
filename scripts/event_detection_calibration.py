"""One fixed normal-only payload normalization comparison on reused source data."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from graphids.data.events import EventRecording
from graphids.detection import (
    Evidence,
    Policy,
    apply_policy,
    classifier_threshold,
    describe_policy,
    parallel_gap_evidence,
    population_masks,
)
from graphids.detection_calibration import (
    ARMS,
    MIN_CALIBRATION,
    MIN_TRAIN,
    SCALE_FLOOR,
    fit_normalization,
    normalize_scores,
    qualify_normalization,
)
from graphids.detection_context import context_scores
from graphids.detection_diagnostics import retention_report
from graphids.detection_io import (
    flatten,
    link,
    load_normal_profiles,
    read_evidence,
    save_decisions,
    save_evidence,
    verify_link,
    write_json,
)
from graphids.detection_parallel import load_parallel, validate_additive
from graphids.detection_profiles import TRANSITION_MASS
from scripts.event_detection_additive import verify_counts
from scripts.event_repeat_report import checkpoint_manifest, source_caches


def calibration_report(report_path, output, *, report_sha256, block=65536):
    started = time.perf_counter()
    if block < 1:
        raise ValueError("positive block required")
    identity = dict(path=str(report_path.resolve()), sha256=report_sha256)
    previous = json.loads(verify_link(identity).read_text())
    if (
        previous.get("status") != "complete"
        or previous["protocol"].get("policy_promotion") is not False
        or previous["protocol"].get("arms") != list(ARMS)
    ):
        raise ValueError("complete frozen source context comparison required")
    parent = json.loads(verify_link(previous["protocol"]["source_report"]).read_text())
    system = json.loads(verify_link(parent["system"]).read_text())
    if (
        parent.get("status") != "complete"
        or system.get("stage") != "source_candidate"
        or system.get("schema_version") != 3
    ):
        raise ValueError("complete source-only additive candidate required")
    policy = Policy(**system["policy"])
    if (
        parent["policy"] != system["policy"]
        or previous["protocol"]["base_policy"] != system["policy"]
    ):
        raise ValueError("frozen base policies differ")
    timing, payload = load_normal_profiles(system["profiles"])
    spec, _ = load_parallel(system, timing)
    validate_additive(policy, Policy(**system["base_policy"]), spec)
    config = yaml.safe_load(
        verify_link(system["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
        raise ValueError("source manifest differs")
    index = json.loads(verify_link(previous["context_profiles"]).read_text())
    if (
        index["base_profiles"] != system["profiles"]
        or index["context_mass"] != TRANSITION_MASS
    ):
        raise ValueError("frozen context lineage differs")
    context = {}
    for vehicle, row in index["vehicles"].items():
        with np.load(verify_link(row["artifact"]), allow_pickle=False) as arrays:
            context[vehicle] = {k: arrays[k] for k in arrays.files}
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source_context_report=identity,
        source_report=previous["protocol"]["source_report"],
        parent_system=parent["system"],
        base_profiles=system["profiles"],
        context_profiles=previous["context_profiles"],
        base_policy=asdict(policy),
        hypothesis="z=(NLL-normal_training_mean)/max(normal_training_population_sd,0.25) per vehicle/CAN ID/physical payload length",
        min_supported_train_frames=MIN_TRAIN,
        min_supported_normal_calibration_frames=MIN_CALIBRATION,
        scale_floor_nats=SCALE_FLOOR,
        fitting="frozen byte-model resubstitution scores on exact verified-normal train_query cohort; no byte-count refit",
        fallback="abstain for insufficient train/calibration exposure, unknown group/vehicle, unsupported positions or unverified/empty payload; no pooling",
        calibration="one threshold per arm: nextafter(max supported verified-normal validation score,+inf); all normal frames including existing alerts",
        added_standalone_normal_fp_allowance=0,
        total_normal_budget="original allowance floor(base rate * ALL verified-normal frames); composed normal decisions equal base, no repeated spending",
        comparison_arms=[*ARMS, *(n + "_normalized" for n in ARMS)],
        block=block,
        candidate_search=False,
        neural_fitting=False,
        neural_inference=False,
        post_hoc_source_analysis=True,
        acceptance_constraints_adopted=False,
        policy_promotion=False,
        independent_evaluation=False,
        system_export=False,
    )
    # Record the fixed hypothesis and all operating rules before source-cache access.
    write_json(output / "protocol.json", protocol)
    source = source_caches(config)
    events = {
        k: EventRecording(
            Path(config["config"]["data"]["cache_root"]) / f"event-v1-{r['digest']}",
            local_context=True,
        )
        for k, r in source.items()
    }
    training = {
        k: e
        for k, e in events.items()
        if e.recording.role == "train_query"
        and e.recording.verified_normal
        and e.recording.payload_length_verified
    }
    for vehicle, row in index["vehicles"].items():
        cohort = [e for e in training.values() if e.recording.vehicle == vehicle]
        if [e.recording.key for e in cohort] != row["recordings"] or sum(
            e.count for e in cohort
        ) != row["rows"]:
            raise ValueError("normal-training cohort differs from frozen context")
    if {e.recording.vehicle for e in training.values()} != set(context):
        raise ValueError("normal-training vehicles differ")
    train_evidence = {}
    for key, e in training.items():
        values = context_scores(e, context, payload, block=block)
        train_evidence[key] = {
            n: Evidence(values[n], values["supported"]) for n in ARMS
        }
    normalization = fit_normalization(training, train_evidence)
    del train_evidence
    records = {k: e for k, e in events.items() if e.recording.role == "val_query"}
    original = read_evidence(
        system["evidence"],
        records,
        required_components=("classifier", "novelty", "gap_additive"),
    )
    raw = read_evidence(previous["added_evidence"], records, required_components=ARMS)
    normalization = qualify_normalization(normalization, records, raw)
    write_json(output / "normalization.json", normalization)
    evidence, coverage = {}, []
    for key, e in records.items():
        normalized = normalize_scores(e, raw[key], normalization)
        evidence[key] = {
            n: original[key][n] for n in ("classifier", "novelty", "gap_additive")
        }
        evidence[key].update({n: raw[key][n] for n in ARMS})
        evidence[key].update(normalized)
        coverage.append(
            dict(
                recording=key,
                vehicle=e.recording.vehicle,
                physical_rows=e.count,
                raw_supported=int(raw[key][ARMS[0]].supported.sum()),
                normalized_supported={
                    n: int(v.supported.sum()) for n, v in normalized.items()
                },
            )
        )
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    if np.any(normal & (labels != 0)) or int(normal.sum()) != policy.normal_frames:
        raise ValueError("verified-normal population differs")
    families = np.concatenate(
        [
            np.full(e.count, source[k]["family"], dtype=object)
            for k, e in records.items()
        ]
    )
    masks = population_masks(families, vehicles, keys)
    baseline = apply_policy(scores, policy)[0]
    rows = [
        describe_policy(
            scores,
            policy,
            labels,
            families,
            vehicles,
            keys,
            normal,
            baseline=baseline,
            masks=masks,
        )
    ]
    verify_counts(rows[0], parent)
    verify_counts(rows[0], previous["candidates"][0])
    thresholds, policies, audits = {}, {policy.identifier: policy}, []
    for arm in protocol["comparison_arms"]:
        component = scores[arm]
        exposure = normal & component.supported
        threshold = classifier_threshold(component.score[exposure], 0)
        if threshold is None:
            raise ValueError(f"no finite supported normal calibration threshold: {arm}")
        triggers = component.supported & (component.score >= threshold)
        if np.any(triggers & normal):
            raise ValueError("standalone branch spends normal FP budget")
        thresholds[arm] = dict(
            threshold=threshold,
            supported_normal_frames=int(exposure.sum()),
            standalone_normal_fp=int((triggers & normal).sum()),
        )
        if arm in ARMS and threshold != previous["thresholds"][arm]["threshold"]:
            raise ValueError("raw threshold differs from archived comparison")
        specialist = "gap_additive_" + arm
        scores[specialist] = parallel_gap_evidence(
            scores["gap_additive"], component, policy.specialist_threshold, threshold
        )
        candidate = replace(policy, specialist=specialist, specialist_threshold=1)
        decisions = apply_policy(scores, candidate)[0]
        if np.any(baseline & ~decisions) or not np.array_equal(
            decisions[normal], baseline[normal]
        ):
            raise ValueError("original alerts or total normal decisions changed")
        row = describe_policy(
            scores,
            candidate,
            labels,
            families,
            vehicles,
            keys,
            normal,
            baseline=baseline,
            masks=masks,
        )
        if (
            row["normal"]["fp"] > policy.allowed_fp
            or row["normal"]["fp"] != policy.achieved_fp
        ):
            raise ValueError("total normal FP accounting differs")
        if arm in ARMS:
            verify_counts(
                row,
                next(
                    r
                    for r in previous["candidates"]
                    if r["identifier"] == candidate.identifier
                ),
            )
        rows.append(row)
        policies[candidate.identifier] = candidate
        start = 0
        for key, e in records.items():
            stop = start + e.count
            evidence[key][specialist] = Evidence(
                scores[specialist].score[start:stop],
                scores[specialist].supported[start:stop],
            )
            selected = component.supported[start:stop]
            normal_recording = e.recording.verified_normal
            values = component.score[start:stop]
            missed = selected & (labels[start:stop] == 1) & ~baseline[start:stop]
            if normal_recording and selected.any():
                maximum = float(values[selected].max())
                for physical_row in np.flatnonzero(selected & (values == maximum))[:1]:
                    audits.append(
                        dict(
                            arm=arm,
                            kind="recording_normal_maximum",
                            recording=key,
                            row=int(physical_row),
                            can_id=int(e.arrays["ids"][physical_row]),
                            length=int(e.arrays["lengths"][physical_row]),
                            score=maximum,
                            base_alert=bool(baseline[start + physical_row]),
                        )
                    )
            audits.append(
                dict(
                    arm=arm,
                    kind="remaining_positive_misses",
                    recording=key,
                    supported_misses=int(missed.sum()),
                    max_score=float(values[missed].max()) if missed.any() else None,
                )
            )
            start = stop
    added = {
        k: {
            n: c
            for n, c in v.items()
            if n not in ("classifier", "novelty", "gap_additive", *ARMS)
        }
        for k, v in evidence.items()
    }
    saved = save_evidence(output / "added-evidence", records, added)
    save_decisions(output / "decisions", records, evidence, policies)
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from scripts.event_model_gate import source_provenance

    head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    report = dict(
        status="complete",
        protocol=protocol,
        candidates=rows,
        thresholds=thresholds,
        coverage=coverage,
        score_audit=audits,
        retention=retention_report(rows[0], rows),
        normalization=link(output / "normalization.json"),
        parent_evidence=system["evidence"],
        added_evidence=saved,
        source_frames=len(labels),
        base_alerts_retained=int(baseline.sum()),
        runtime_seconds=time.perf_counter() - started,
        provenance=dict(
            git_head=head,
            source_hashes=link(output / "source-sha256.json"),
            dependencies=link(output / "dependency-versions.json"),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        ),
        interpretation="One fixed training-only normalization hypothesis on reused source data; exploratory results, no independent gain, automatic selection or promotion.",
    )
    write_json(output / "report.json", report)
    lines = [
        "# Fixed payload-score calibration",
        "",
        report["interpretation"],
        "",
        "| Policy | Non-DoS TP | All-negative FP | Normal FP | DoS TP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['identifier']} | {r['non_dos']['tp']} | {r['aggregate']['fp']} | {r['normal']['fp']} | {r['dos']['tp']} |"
        for r in rows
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
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-report", type=Path, required=True)
    parser.add_argument("--context-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run calibration comparison in a CPU Slurm allocation")
    result = calibration_report(
        args.context_report, args.output, report_sha256=args.context_report_sha256
    )
    print(
        json.dumps(dict(status=result["status"], source_frames=result["source_frames"]))
    )


if __name__ == "__main__":
    main()
