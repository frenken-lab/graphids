"""Source-only studies; shared plumbing with explicit experiment protocols."""

from __future__ import annotations

import csv
import json
import os
import resource
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from graphids.detection.analysis import (
    audit_timing_support,
    corroborate_early_gap,
    describe_policy,
    population_masks,
    ranking_report,
    retention_report,
    study,
)
from graphids.detection.artifacts import (
    flatten,
    link,
    load_normal_profiles,
    read_evidence,
    read_saved_evidence,
    save_decisions,
    save_evidence,
    save_normal_profiles,
    statistical_evidence,
    verify_link,
    write_json,
)
from graphids.detection.core import (
    PRIMARY_RATE,
    Evidence,
    Policy,
    apply_policy,
    fit_policy,
    parallel_gap_evidence,
)
from graphids.detection.profiles import (
    ARMS,
    MIN_CALIBRATION,
    MIN_TRAIN,
    SCALE_FLOOR,
    TRANSITION_MASS,
    ParallelGapSpec,
    context_scores,
    control_scores,
    extend_timing_support,
    fit_context_profiles,
    fit_controls,
    fit_normalization,
    fit_payload_profiles,
    load_parallel,
    normalize_scores,
    payload_scores,
    qualify_normalization,
    score_parallel,
    timing_features,
)
from graphids.detection.source import (
    additive_source,
    checkpoint_manifest,
    load_source,
    normal_threshold,
    publish_artifacts,
    publish_provenance,
    source_configuration,
    source_families,
    verify_counts,
)
from graphids.metrics import frame_metrics
from scripts.event_quality_suite import verify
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

    started = time.perf_counter()
    config, manifest, directory, checkpoint, expected, inputs = selected_suite(
        suite, "classification"
    )
    source, events = load_source(config)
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
    families = source_families(records, source)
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
    git_head = publish_provenance(output)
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
    publish_artifacts(output)
    return report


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
    config = source_configuration(system)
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
    source, events = load_source(config)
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
    families = source_families(records, source)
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
    head = publish_provenance(output)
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
    publish_artifacts(output)
    return result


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
    config = source_configuration(system)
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
    source, records = load_source(config, roles=("val_query",))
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
    families = source_families(records, source)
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
    head = publish_provenance(output)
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
    publish_artifacts(output)
    return result


def context_report(report_path, output, *, report_sha256, block=65536):
    started = time.perf_counter()
    if block < 1:
        raise ValueError("block must be positive")
    identity = dict(path=str(report_path.resolve()), sha256=report_sha256)
    parent = json.loads(verify_link(identity).read_text())
    candidate = additive_source(parent)
    system, policy, payload, config = (
        candidate.system,
        candidate.policy,
        candidate.payload,
        candidate.config,
    )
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
    source, events = load_source(config)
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
    families = source_families(records, source)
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
        threshold = normal_threshold(scores[name], normal)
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
    head = publish_provenance(output)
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
    publish_artifacts(output)
    return report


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
    candidate = additive_source(parent, base_policy=previous["protocol"]["base_policy"])
    system, policy, payload, config = (
        candidate.system,
        candidate.policy,
        candidate.payload,
        candidate.config,
    )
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
    source, events = load_source(config)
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
    families = source_families(records, source)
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
        threshold = normal_threshold(component, normal)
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
    head = publish_provenance(output)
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
    publish_artifacts(output)
    return report
