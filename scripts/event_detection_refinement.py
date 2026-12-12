"""Audit and refine gap specialists on saved source evidence inside CPU Slurm.

Fixed experiment: extend missing timing support, and require byte corroboration
for early gaps. Fits statistical profiles on normal training and zero-FP gap
thresholds on normal validation. No neural fitting or system promotion.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from graphids.artifacts import link, verify_link
from graphids.data.events import EventRecording
from graphids.detection import (
    PRIMARY_RATE,
    Evidence,
    Policy,
    apply_policy,
    describe_policy,
    fit_policy,
    parallel_gap_evidence,
    population_masks,
)
from graphids.detection_diagnostics import (
    audit_timing_support,
    corroborate_early_gap,
)
from graphids.detection_io import (
    flatten,
    load_normal_profiles,
    read_evidence,
    save_decisions,
    save_evidence,
    write_json,
)
from graphids.detection_profiles import (
    control_scores,
    extend_timing_support,
    payload_scores,
    timing_features,
)
from scripts.event_repeat_report import checkpoint_manifest, source_caches

SPECIALISTS = (
    "gap_extended",
    "gap_byte_confirmed",
    "gap_extended_byte_confirmed",
    "gap_parallel",
)


def refinement_report(report_path, output, *, report_sha256, prior_refinement=None):
    started = time.perf_counter()
    identity = link(report_path)
    if identity["sha256"] != report_sha256:
        raise ValueError("source report hash differs")
    parent = json.loads(report_path.read_text())
    if parent.get("status") != "complete":
        raise ValueError("complete source report required")
    system = json.loads(verify_link(parent["system"]).read_text())
    if system.get("stage") != "source_diagnostic":
        raise ValueError("refinement requires a source-only system")
    config = yaml.safe_load(
        verify_link(system["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
        raise ValueError("source configuration/manifest differs")
    prior_identity = None
    if prior_refinement is not None:
        prior_identity = link(prior_refinement)
        prior = json.loads(prior_refinement.read_text())
        if (
            prior.get("status") != "complete"
            or prior["protocol"]["source_report"] != identity
        ):
            raise ValueError(
                "prior refinement must use the same complete source report"
            )
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source_report=identity,
        parent_system=parent["system"],
        rate=PRIMARY_RATE,
        fraction=0.0,
        min_support=32,
        max_pairs_per_id_per_recording=65536,
        byte_quantile=0.99,
        byte_threshold="next float above vehicle normal-training byte-transition q99",
        early_gap_gate="supported byte score >= training threshold; late gaps unchanged",
        profile_fitting="verified-normal train_query only",
        threshold_fitting="verified-normal val_query only; zero specialist FP allowance",
        classifier="frozen classifier-plus-novelty threshold",
        specialists=list(SPECIALISTS),
        parallel_gap="OR legacy and missing-ID gap branches, each with its own normal-only zero-FP threshold",
        prior_refinement=prior_identity,
        post_hoc_source_analysis=True,
        neural_fitting=False,
        policy_promotion=False,
    )
    # Commit the experiment definition before opening source caches or scores.
    write_json(output / "protocol.json", protocol)
    source = source_caches(config)
    events = {
        key: EventRecording(
            Path(config["config"]["data"]["cache_root"]) / f"event-v1-{row['digest']}",
            local_context=True,
        )
        for key, row in source.items()
    }
    training = [
        e
        for e in events.values()
        if e.recording.role == "train_query" and e.recording.verified_normal
    ]
    records = {key: e for key, e in events.items() if e.recording.role == "val_query"}
    original = read_evidence(system["evidence"], records)
    timing, payload = load_normal_profiles(system["profiles"])
    audit = audit_timing_support(training, timing)
    write_json(output / "timing-support-audit.json", audit)
    flat_audit = [{k: v for k, v in row.items() if k != "recordings"} for row in audit]
    with (output / "timing-support-audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_audit[0]))
        writer.writeheader()
        writer.writerows(flat_audit)
    extended = extend_timing_support(training, timing)
    write_json(output / "extended-timing-profiles.json", extended)
    training_bytes = {}
    for e in training:
        values = payload_scores(e, payload)
        training_bytes.setdefault(e.recording.vehicle, []).append(
            values["byte_transition"][values["byte_supported"]]
        )
    byte_thresholds = {}
    for vehicle, parts in training_bytes.items():
        values = np.concatenate(parts)
        byte_thresholds[vehicle] = dict(
            supported_training_frames=len(values),
            threshold=float(
                np.nextafter(np.quantile(values, protocol["byte_quantile"]), np.inf)
            )
            if len(values)
            else None,
        )
    evidence, added = {}, {}
    for key, e in records.items():
        components = original[key]
        values = control_scores(e, extended)
        gap = Evidence(values["gap"], values["gap_supported"])
        added_ids = (
            extended.get(e.recording.vehicle, {})
            .get("timing_support_extension", {})
            .get("added_ids", [])
        )
        new = dict(
            gap_extended=gap,
            gap_missing=Evidence(
                gap.score, gap.supported & np.isin(e.arrays["ids"], added_ids)
            ),
        )
        threshold = byte_thresholds.get(e.recording.vehicle, {}).get("threshold")
        for profiles, base, name in (
            (timing, components["gap"], "gap_byte_confirmed"),
            (extended, gap, "gap_extended_byte_confirmed"),
        ):
            profile = profiles.get(e.recording.vehicle)
            signed = (
                timing_features(
                    e,
                    np.asarray(profile["timing_ids"], dtype=np.int64),
                    np.asarray(profile["timing_statistics"]),
                )["normalized_gap"]
                if profile is not None
                else np.zeros(e.count)
            )
            new[name] = corroborate_early_gap(
                base, signed, components["byte_transition"], threshold
            )
        added[key] = new
        retained = {"classifier", "novelty", "gap"}
        if system["policy"]["specialist"] is not None:
            retained.add(system["policy"]["specialist"])
        evidence[key] = {name: components[name] for name in sorted(retained)} | new
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    if (normal & (labels != 0)).any():
        raise ValueError("verified-normal validation contains nonnormal labels")
    families = np.concatenate(
        [
            np.full(e.count, source[key]["family"], dtype=object)
            for key, e in records.items()
        ]
    )
    masks = population_masks(families, vehicles, keys)
    baseline = Policy(**system["comparisons"]["classifier_novelty"])
    if fit_policy(scores, normal, novelty=True) != baseline:
        raise ValueError("frozen baseline does not reproduce normal-validation fitting")
    branch_policies = {
        name: fit_policy(scores, normal, novelty=True, specialist=name, fraction=0)
        for name in ("gap", "gap_missing")
    }
    scores["gap_parallel"] = parallel_gap_evidence(
        scores["gap"],
        scores["gap_missing"],
        branch_policies["gap"].specialist_threshold,
        branch_policies["gap_missing"].specialist_threshold,
    )
    start = 0
    for key, e in records.items():
        stop = start + e.count
        parallel = Evidence(
            scores["gap_parallel"].score[start:stop],
            scores["gap_parallel"].supported[start:stop],
        )
        added[key]["gap_parallel"] = parallel
        evidence[key]["gap_parallel"] = parallel
        start = stop
    evidence_index = save_evidence(output / "added-evidence", records, added)
    reference = {
        row["identifier"]: Policy(**row["policy"])
        for row in parent["candidates"]
        if row["policy"]["rate"] == PRIMARY_RATE
        and row["policy"]["feasible"]
        and (
            row["identifier"] == baseline.identifier
            or row["identifier"] == parent["selected"][str(PRIMARY_RATE)]["identifier"]
            or (row["policy"]["specialist"] == "gap" and row["policy"]["fraction"] == 0)
        )
    }
    policies = reference | {
        name: fit_policy(scores, normal, novelty=True, specialist=name, fraction=0)
        for name in SPECIALISTS
    }
    predicted, _ = apply_policy(scores, baseline)
    rows, feasible = [], {}
    for name, policy in policies.items():
        if not policy.feasible:
            rows.append(dict(identifier=policy.identifier, policy=asdict(policy)))
            continue
        row = describe_policy(
            scores,
            policy,
            labels,
            families,
            vehicles,
            keys,
            normal,
            baseline=predicted,
            masks=masks,
        )
        if name in reference:
            old = next(
                r
                for r in parent["candidates"]
                if r["identifier"] == name and r["policy"]["rate"] == PRIMARY_RATE
            )
            for key, counts in row["by_recording"].items():
                if any(
                    counts[k] != old["by_recording"][key][k]
                    for k in ("tp", "fp", "physical_rows")
                ):
                    raise ValueError(
                        "frozen reference decisions differ from parent report"
                    )
        else:
            decisions, _ = apply_policy(scores, policy)
            if (
                predicted & ~decisions
            ).any() or policy.classifier_threshold != baseline.classifier_threshold:
                raise RuntimeError(
                    "additive refinement lost a frozen baseline detection"
                )
            if name == "gap_parallel" and branch_policies["gap"].feasible:
                legacy_decisions, _ = apply_policy(scores, branch_policies["gap"])
                if (legacy_decisions & ~decisions).any():
                    raise RuntimeError(
                        "parallel refinement lost a legacy gap detection"
                    )
        if row["normal"]["fp"] > policy.allowed_fp:
            raise RuntimeError("refinement exceeds normal-validation FP budget")
        rows.append(row)
        feasible[policy.identifier] = policy
    save_decisions(output / "decisions", records, evidence, feasible)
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
        timing_support_audit=link(output / "timing-support-audit.json"),
        extended_timing_profiles=link(output / "extended-timing-profiles.json"),
        added_evidence=evidence_index,
        parent_evidence=system["evidence"],
        byte_thresholds=byte_thresholds,
        parallel_branch_calibration={
            name: asdict(p) for name, p in branch_policies.items()
        },
        interpretation="Post-hoc source development experiment; no independent confirmation or policy promotion.",
        runtime_seconds=time.perf_counter() - started,
        provenance=dict(
            git_head=head,
            source_hashes=link(output / "source-sha256.json"),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        ),
    )
    write_json(output / "report.json", result)
    lines = [
        "# Source gap-specialist refinement",
        "",
        result["interpretation"],
        "",
        "| Policy | Feasible | Non-DoS TP | All-negative FP | Normal FP | DoS TP |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["policy"]["feasible"]:
            lines.append(
                f"| {row['identifier']} | yes | {row['non_dos']['tp']} | {row['aggregate']['fp']} | {row['normal']['fp']} | {row['dos']['tp']} |"
            )
        else:
            lines.append(
                f"| {row['identifier']} | {row['policy']['reason']} | — | — | — | — |"
            )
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
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-refinement", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source refinement inside a CPU Slurm allocation")
    result = refinement_report(
        args.report.resolve(),
        args.output.resolve(),
        report_sha256=args.report_sha256,
        prior_refinement=args.prior_refinement.resolve()
        if args.prior_refinement
        else None,
    )
    print(json.dumps(dict(status=result["status"], output=str(args.output))))


if __name__ == "__main__":
    main()
