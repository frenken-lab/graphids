"""One fixed normal-trained adjacent-byte hypothesis on frozen source traffic.

Compare temporal bytes and adjacent-byte context at zero added normal FP. No
neural fitting/inference, target access, threshold grid or policy promotion.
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
    Evidence,
    Policy,
    apply_policy,
    classifier_threshold,
    describe_policy,
    parallel_gap_evidence,
    population_masks,
)
from graphids.detection_context import context_scores, fit_context_profiles
from graphids.detection_diagnostics import retention_report
from graphids.detection_io import (
    flatten,
    load_normal_profiles,
    read_evidence,
    save_decisions,
    save_evidence,
    write_json,
)
from graphids.detection_parallel import load_parallel, validate_additive
from graphids.detection_profiles import TRANSITION_MASS
from scripts.event_detection_additive import verify_counts
from scripts.event_repeat_report import checkpoint_manifest, source_caches


def context_report(report_path, output, *, report_sha256, block=65536):
    started = time.perf_counter()
    if block < 1:
        raise ValueError("block must be positive")
    identity = dict(path=str(report_path.resolve()), sha256=report_sha256)
    parent = json.loads(verify_link(identity).read_text())
    system = json.loads(verify_link(parent["system"]).read_text())
    if (
        parent.get("status") != "complete"
        or system.get("stage") != "source_candidate"
        or system.get("schema_version") != 3
    ):
        raise ValueError("complete source-only additive candidate required")
    policy = Policy(**system["policy"])
    if parent["policy"] != system["policy"]:
        raise ValueError("candidate report and system policies differ")
    timing, payload = load_normal_profiles(system["profiles"])
    spec, _ = load_parallel(system, timing)
    validate_additive(policy, Policy(**system["base_policy"]), spec)
    config = yaml.safe_load(
        verify_link(system["classifier"]["configuration"]).read_text()
    )
    if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
        raise ValueError("source configuration/manifest differs")
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source_report=identity,
        parent_system=parent["system"],
        base_profiles=system["profiles"],
        base_policy=asdict(policy),
        block=block,
        hypothesis="predict a byte from the preceding current-frame byte and previous same-ID byte, backing off to frozen temporal bytes",
        conditioning="earlier byte positions and earlier same-ID frames only; first byte remains temporal",
        context_mass=TRANSITION_MASS,
        profile_fitting="all verified-normal train_query rows with verified payload lengths; no query count updates",
        calibration="next representable float above maximum supported verified-normal validation score, separately for each arm",
        added_normal_fp_allowance=0,
        arms=["byte_transition", "byte_context"],
        candidate_search=False,
        neural_fitting=False,
        neural_inference=False,
        post_hoc_source_analysis=True,
        acceptance_constraints_adopted=False,
        policy_promotion=False,
        independent_evaluation=False,
        system_export=False,
    )
    # Freeze the single hypothesis and matched control before source-cache access.
    write_json(output / "protocol.json", protocol)
    source = source_caches(config)
    events = {
        k: EventRecording(
            Path(config["config"]["data"]["cache_root"]) / f"event-v1-{r['digest']}",
            local_context=True,
        )
        for k, r in source.items()
    }
    training = [e for e in events.values() if e.recording.role == "train_query"]
    records = {k: e for k, e in events.items() if e.recording.role == "val_query"}
    base_training = json.loads(verify_link(system["profiles"]).read_text())["payload"]
    profiles = fit_context_profiles(training, base_training, block=block)
    profile_dir = output / "context-profiles"
    profile_dir.mkdir()
    profile_index = {}
    for i, (vehicle, profile) in enumerate(profiles.items()):
        path = profile_dir / f"profile-{i:02d}.npz"
        np.savez_compressed(
            path,
            **{k: v for k, v in profile.items() if k.endswith(("_keys", "_counts"))},
        )
        profile_index[vehicle] = dict(
            recordings=profile["recordings"],
            rows=profile["rows"],
            contexts=len(profile["context_keys"]),
            joint_states=len(profile["joint_keys"]),
            training_context_bytes=int(profile["joint_counts"].sum()),
            artifact=link(path),
        )
    write_json(
        profile_dir / "index.json",
        dict(
            base_profiles=system["profiles"],
            context_mass=TRANSITION_MASS,
            vehicles=profile_index,
        ),
    )
    original = read_evidence(
        system["evidence"],
        records,
        required_components=("classifier", "novelty", "gap_additive"),
    )
    evidence, coverage, context_metadata = {}, [], {}
    for key, e in records.items():
        result = context_scores(e, profiles, payload, block=block)
        evidence[key] = {
            k: original[key][k] for k in ("classifier", "novelty", "gap_additive")
        }
        for name in protocol["arms"]:
            evidence[key][name] = Evidence(result[name], result["supported"])
        context_metadata[key] = result
        coverage.append(
            dict(
                recording=key,
                vehicle=e.recording.vehicle,
                family=source[key]["family"],
                physical_rows=e.count,
                supported_frames=int(result["supported"].sum()),
                fully_conditioned_frames=int(result["context_complete"].sum()),
                eligible_context_bytes=int(result["context_positions"].sum()),
                observed_context_bytes=int(result["observed_context_positions"].sum()),
            )
        )
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    if np.any(normal & (labels != 0)) or int(normal.sum()) != policy.normal_frames:
        raise ValueError("normal-validation exposure differs from frozen source")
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
    thresholds, policies = {}, {policy.identifier: policy}
    for name in protocol["arms"]:
        supported = normal & scores[name].supported
        threshold = classifier_threshold(scores[name].score[supported], 0)
        if threshold is None:
            raise ValueError(f"supported finite normal threshold required: {name}")
        thresholds[name] = dict(
            threshold=threshold,
            supported_normal_frames=int(supported.sum()),
            normal_triggers=int((supported & (scores[name].score >= threshold)).sum()),
        )
        specialist = f"gap_additive_{name}"
        scores[specialist] = parallel_gap_evidence(
            scores["gap_additive"], scores[name], policy.specialist_threshold, threshold
        )
        candidate = replace(policy, specialist=specialist, specialist_threshold=1)
        decisions = apply_policy(scores, candidate)[0]
        if np.any(baseline & ~decisions) or not np.array_equal(
            decisions[normal], baseline[normal]
        ):
            raise ValueError(
                "payload composition changed original alerts or normal decisions"
            )
        rows.append(
            describe_policy(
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
        )
        policies[candidate.identifier] = candidate
        start = 0
        for key, e in records.items():
            stop = start + e.count
            evidence[key][specialist] = Evidence(
                scores[specialist].score[start:stop],
                scores[specialist].supported[start:stop],
            )
            start = stop
    attribution = []
    for key, e in records.items():
        before = apply_policy(evidence[key], policy)[0]
        contextual = apply_policy(evidence[key], list(policies.values())[-1])[0]
        control = apply_policy(evidence[key], list(policies.values())[1])[0]
        current_labels, ids = e.arrays["labels"], e.arrays["ids"]
        relevant = (
            (contextual & ~before)
            | ((current_labels == 1) & ~contextual)
            | (contextual != control)
        )
        for can_id in np.unique(ids[relevant]):
            selected = ids == can_id
            attribution.append(
                dict(
                    recording=key,
                    family=source[key]["family"],
                    can_id=int(can_id),
                    can_id_hex=f"0x{int(can_id):X}",
                    added_tp=int(
                        (selected & contextual & ~before & (current_labels == 1)).sum()
                    ),
                    added_fp=int(
                        (selected & contextual & ~before & (current_labels == 0)).sum()
                    ),
                    remaining_misses=int(
                        (selected & ~contextual & (current_labels == 1)).sum()
                    ),
                    gained_tp_over_control=int(
                        (selected & contextual & ~control & (current_labels == 1)).sum()
                    ),
                    lost_tp_vs_control=int(
                        (selected & control & ~contextual & (current_labels == 1)).sum()
                    ),
                    context_supported_misses=int(
                        (
                            selected
                            & ~contextual
                            & (current_labels == 1)
                            & context_metadata[key]["supported"]
                        ).sum()
                    ),
                )
            )
    saved = save_evidence(
        output / "added-evidence",
        records,
        {
            k: {
                n: c
                for n, c in v.items()
                if n not in ("classifier", "novelty", "gap_additive")
            }
            for k, v in evidence.items()
        },
    )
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
        attribution=attribution,
        retention=retention_report(rows[0], rows),
        context_profiles=link(profile_dir / "index.json"),
        parent_evidence=system["evidence"],
        added_evidence=saved,
        source_frames=len(labels),
        runtime_seconds=time.perf_counter() - started,
        provenance=dict(
            git_head=head,
            source_hashes=link(output / "source-sha256.json"),
            dependencies=link(output / "dependency-versions.json"),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        ),
        interpretation="Fixed adjacent-byte hypothesis and temporal control on reused source data. No automatic winner selection, promotion, independent improvement or incident relabeling.",
    )
    write_json(output / "report.json", report)
    lines = [
        "# Adjacent-byte payload context",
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
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "run source context fitting/scoring inside a Slurm allocation"
        )
    result = context_report(args.report, args.output, report_sha256=args.report_sha256)
    print(
        json.dumps(dict(status=result["status"], source_frames=result["source_frames"]))
    )


if __name__ == "__main__":
    main()
