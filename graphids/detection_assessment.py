"""Prospectively approved calibration/evaluation without the training datamodule."""

from __future__ import annotations

import json
import resource
import time
from dataclasses import asdict
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids.artifacts import Artifact, link, verify_link
from graphids.data.recordings import Recording
from graphids.detection import (
    Evidence,
    Policy,
    apply_policy,
    describe_policy,
    fit_policy,
    ranking_report,
)
from graphids.detection_io import (
    flatten,
    load_normal_profiles,
    save_decisions,
    save_evidence,
    statistical_evidence,
    write_json,
)
from graphids.detection_parallel import (
    calibrate_additive,
    calibrate_parallel,
    load_parallel,
    score_parallel,
    validate_additive,
)


class AssessmentRecording(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording: Recording
    family: str = Field(min_length=1)
    modality: Literal["normal", "injection", "suppression", "masquerade"]
    role: str = Field(pattern=r"^(calibration|evaluation)$")
    relationship: str = Field(pattern=r"^(known_vehicle|held_out_vehicle)$")
    acquisition_groups: list[str] = Field(min_length=1)
    approved: bool = False
    ingestion_reviewed: bool = False
    prior_use_disclosed: bool = False
    untouched: bool = False


class AssessmentRoster(BaseModel):
    """Explicit reviewed group mapping; no automatic acquisition approval."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, ge=1, le=1)
    source_manifest_digest: str
    reviewer: str = ""
    review_evidence: list[Artifact] = Field(default_factory=list)
    source_groups: dict[str, list[str]] = Field(default_factory=dict)
    records: list[AssessmentRecording] = Field(default_factory=list)


def roster_readiness(system, roster, phase):
    """Read metadata only. Never touch candidate paths or checkpoint parameters."""
    if phase not in ("calibration", "evaluation"):
        raise ValueError("invalid assessment phase")
    source = json.loads(verify_link(system["source_manifest"]).read_text())
    # The source digest also binds paths and roles, exactly as the checkpoint does.
    from graphids.data.recordings import CANRecordingManifest

    manifest = CANRecordingManifest(
        tuple(Recording(**r) for r in source["records"]),
        version=source["version"],
        provenance_reviewed=source["provenance_reviewed"],
    )
    manifest.validate(verify_files=False)
    if manifest.digest != system["source_manifest_digest"]:
        raise ValueError("system source manifest digest differs")
    failures = []
    if roster.source_manifest_digest != manifest.digest:
        failures.append("roster source manifest identity differs")
    if not roster.reviewer or not roster.review_evidence:
        failures.append("reviewer and hash-bound provenance evidence required")
    source_keys = {r.key for r in manifest.records}
    if set(roster.source_groups) != source_keys or any(
        not groups or any(not g for g in groups)
        for groups in roster.source_groups.values()
    ):
        failures.append("complete reviewed source acquisition/replay groups required")
    source_groups = {g for groups in roster.source_groups.values() for g in groups}
    source_vehicles = {r.vehicle for r in manifest.records}
    source_hashes = {r.sha256 for r in manifest.records}
    source_sessions = {(r.vehicle, r.session) for r in manifest.records}
    seen_keys, seen_hashes, group_roles, session_roles = set(), set(), {}, {}
    for entry in roster.records:
        rec = entry.recording
        if (
            not entry.approved
            or not entry.ingestion_reviewed
            or not entry.prior_use_disclosed
        ):
            failures.append(
                f"unapproved provenance/ingestion/use disclosure: {rec.key}"
            )
        if any(not g for g in entry.acquisition_groups) or source_groups.intersection(
            entry.acquisition_groups
        ):
            failures.append(f"source acquisition/replay overlap: {rec.key}")
        session = (rec.vehicle, rec.session)
        if rec.sha256 in source_hashes or session in source_sessions:
            failures.append(f"source content/session overlap: {rec.key}")
        if rec.key in seen_keys or rec.sha256 in seen_hashes:
            failures.append(f"duplicate assessment identity/content: {rec.key}")
        seen_keys.add(rec.key)
        seen_hashes.add(rec.sha256)
        for identity in entry.acquisition_groups:
            if identity in group_roles and group_roles[identity] != entry.role:
                failures.append(
                    f"calibration/evaluation acquisition overlap: {identity}"
                )
            group_roles[identity] = entry.role
        if session in session_roles and session_roles[session] != entry.role:
            failures.append(f"calibration/evaluation session overlap: {rec.key}")
        session_roles[session] = entry.role
        known = rec.vehicle in source_vehicles
        if known != (entry.relationship == "known_vehicle"):
            failures.append(f"incorrect vehicle relationship: {rec.key}")
        if entry.role == "calibration":
            if not known or not rec.verified_normal or rec.role != "target_calibration":
                failures.append(
                    f"calibration requires independent source-vehicle normal exposure: {rec.key}"
                )
        elif rec.role not in ("target_normal_test", "target_attack_test"):
            failures.append(f"evaluation role required: {rec.key}")
        if entry.family == "normal" and not rec.verified_normal:
            failures.append(f"normal exposure lacks provenance: {rec.key}")
        if rec.verified_normal and entry.family != "normal":
            failures.append(f"verified normal family differs: {rec.key}")
        if rec.verified_normal != (entry.modality == "normal"):
            failures.append(f"normal modality/provenance differs: {rec.key}")
        if entry.modality not in ("normal", "injection"):
            failures.append(
                f"primary frame assessment requires injection or normal exposure, not {entry.modality}: {rec.key}"
            )
    if not any(e.role == phase for e in roster.records):
        failures.append(f"no approved {phase} recordings")
    return dict(
        status="not_ready" if failures else "ready",
        phase=phase,
        requirements=sorted(set(failures)),
        approved_recordings=sum(e.role == phase and e.approved for e in roster.records),
    )


def verify_system(system):
    version = system.get("schema_version")
    stages = {
        1: ("source_diagnostic", "calibrated"),
        2: ("source_candidate", "calibrated"),
        3: ("source_candidate", "calibrated"),
    }
    if version not in stages or system.get("stage") not in stages[version]:
        raise ValueError("unsupported detector system")
    for entry in [system["classifier"], *system.get("neural", {}).values()]:
        verify_link(entry)
        verify_link(entry["configuration"])
        if entry["source_manifest_digest"] != system["source_manifest_digest"]:
            raise ValueError("component checkpoint source differs")
    for entry in system.get("inputs", []):
        verify_link(entry)
    timing, _ = load_normal_profiles(system["profiles"])
    if "parent_system" in system:
        verify_link(system["parent_system"])
    if "calibration_roster" in system:
        verify_link(system["calibration_roster"])
    for entry in system.get("implementation", {}).values():
        if isinstance(entry, dict):
            verify_link(entry)
    policy = Policy(**system["policy"])
    if not policy.feasible:
        raise ValueError("frozen system policy is infeasible")
    if version == 2:
        load_parallel(system, timing)
        if (
            policy.specialist != "gap_parallel"
            or not policy.novelty
            or policy.fraction != 0
            or policy.specialist_threshold is None
            or not 0 < policy.specialist_threshold <= 1
        ):
            raise ValueError("invalid frozen parallel policy")
    elif version == 3:
        spec, _ = load_parallel(system, timing)
        validate_additive(policy, Policy(**system["base_policy"]), spec)
    elif "parallel_gap" in system or policy.specialist in (
        "gap_parallel",
        "gap_additive",
    ):
        raise ValueError("parallel gaps require detector schema version 2")
    if version != 3 and (
        "base_policy" in system or policy.specialist == "gap_additive"
    ):
        raise ValueError("additive gaps require detector schema version 3")
    return policy


def load_models(system, policy, device):
    import torch

    from graphids.models.event_graph_mamba import EventGraphMamba

    identities = dict(classifier=system["classifier"])
    if policy.specialist in system.get("neural", {}):
        identities[policy.specialist] = system["neural"][policy.specialist]
    result = {}
    for name, identity in identities.items():
        model = EventGraphMamba.load_from_checkpoint(
            verify_link(identity), map_location="cpu", weights_only=False
        )
        if model._source_manifest_digest != system["source_manifest_digest"]:
            raise ValueError("loaded checkpoint source differs")
        if model.hparams.backend == "official" and not str(device).startswith("cuda"):
            raise ValueError("official Mamba checkpoint needs CUDA assessment")
        if name != "classifier" and (
            model.hparams.execution_mode != "full" or model.hparams.payload_weight <= 0
        ):
            raise ValueError("neural comparator needs a trained payload head")
        if name == "classifier" and model.hparams.classification_weight <= 0:
            raise ValueError("trained classifier required")
        result[name] = model.to(torch.device(device)).eval()
    return result


def score_models(models, events, directory, *, chunk_events=16384, row_limit=None):
    """Stream each frozen model independently; no trainer, losses, or fitting."""
    import torch

    if chunk_events < 1:
        raise ValueError("chunk size must be positive")
    count = events.count if row_limit is None else min(events.count, row_limit)
    if count < 1:
        raise ValueError("model scoring requires positive exposure")
    result = {}
    for name, model in models.items():
        path = directory / f"{name}.npy"
        score = np.lib.format.open_memmap(
            path, mode="w+", dtype="float64", shape=(count,)
        )
        support = (
            np.ones(count, bool)
            if name == "classifier"
            else (events.arrays["lengths"][:count] > 0)
            & events.recording.payload_length_verified
        )
        state = None
        buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
        with torch.inference_mode():
            for start in range(0, count, chunk_events):
                stop = min(count, start + chunk_events)
                batch = events.batch(start, stop).to(model.device)
                output, state = model.stream(batch, state)
                if name == "classifier":
                    values = output["classification_logits"].sigmoid()
                else:
                    nll = model._payload_nll(output["payload_logits"], batch.payload)
                    mask = (
                        torch.arange(8, device=model.device)[None]
                        < batch.lengths[:, None]
                    ) & batch.payload_length_verified
                    values = (nll * mask).sum(-1) / mask.sum(-1).clamp_min(1)
                score[start:stop] = values.cpu().numpy()
        if state.next_row != count or any(
            not torch.equal(v, buffers[k]) for k, v in model.named_buffers()
        ):
            raise ValueError("assessment coverage or frozen buffers changed")
        score.flush()
        result[name] = Evidence(score, np.asarray(support, dtype=bool))
    return result


def assessment(
    system_path,
    system_sha256,
    roster_path,
    output,
    *,
    phase,
    cache_root,
    device="cuda",
    chunk_events=16384,
    prepare=False,
):
    """Refuse before traffic access unless the complete metadata gate passes."""
    started = time.perf_counter()
    system_path = verify_link(dict(path=str(system_path), sha256=system_sha256))
    system = json.loads(system_path.read_text())
    roster = AssessmentRoster.model_validate_json(roster_path.read_text())
    if (
        "calibration_roster" in system
        and link(roster_path)["sha256"] != system["calibration_roster"]["sha256"]
    ):
        raise ValueError("evaluation roster differs from frozen calibration roster")
    ready = roster_readiness(system, roster, phase)
    output.mkdir(parents=True, exist_ok=False)
    if ready["status"] != "ready":
        write_json(output / "readiness.json", ready)
        return ready
    for artifact in roster.review_evidence:
        verify_link(artifact.model_dump())
    policy = verify_system(system)
    if prepare:
        write_json(
            output / "readiness.json",
            ready | dict(system=link(system_path), roster=link(roster_path)),
        )
        return ready
    import torch

    from graphids.data.events import EventRecording, materialize_events

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    timing, payload = load_normal_profiles(system["profiles"])
    parallel = (
        load_parallel(system, timing) if system["schema_version"] in (2, 3) else None
    )
    models = load_models(system, policy, device)
    records, evidence, families, relationships = {}, {}, [], []
    for number, entry in enumerate(e for e in roster.records if e.role == phase):
        rec = entry.recording
        # materialize_events verifies hashes and full ingestion; only approved files reach here.
        events = EventRecording(materialize_events(rec, cache_root), local_context=True)
        records[rec.key] = events
        directory = output / f"scores-{number:03d}"
        directory.mkdir()
        scores = score_models(models, events, directory, chunk_events=chunk_events)
        if parallel is None:
            scores.update(statistical_evidence(events, timing, payload))
        else:
            spec, extended = parallel
            scores.update(
                score_parallel(
                    events, timing, extended, spec, directory, chunk_events=chunk_events
                )
            )
            if system["schema_version"] == 3:
                scores["gap_additive"] = scores.pop("gap_parallel")
        evidence[rec.key] = scores
        families.append(np.full(events.count, entry.family, dtype=object))
        relationships.append(np.full(events.count, entry.relationship, dtype=object))
    scores, labels, vehicles, keys, normal = flatten(records, evidence)
    families, relationships = np.concatenate(families), np.concatenate(relationships)
    if phase == "calibration":
        if not normal.all() or (labels != 0).any():
            raise ValueError("calibration accepts verified-normal observations only")
        if parallel is not None:
            calibrator = (
                calibrate_additive
                if system["schema_version"] == 3
                else calibrate_parallel
            )
            policy, spec, branch_policies, failures = calibrator(
                scores, normal, policy, parallel[0]
            )
            if failures:
                result = dict(status="not_ready", phase=phase, requirements=failures)
                write_json(output / "readiness.json", result)
                return result
            start = 0
            for key, events in records.items():
                stop = start + events.count
                evidence[key][policy.specialist] = Evidence(
                    scores[policy.specialist].score[start:stop],
                    scores[policy.specialist].supported[start:stop],
                )
                start = stop
        else:
            policy = fit_policy(
                scores,
                normal,
                novelty=policy.novelty,
                specialist=policy.specialist,
                fraction=policy.fraction,
                rate=policy.rate,
            )
        if not policy.feasible:
            result = dict(status="not_ready", phase=phase, requirements=[policy.reason])
            write_json(output / "readiness.json", result)
            return result
        comparisons = {}
        for name, parameters in system.get("comparisons", {}).items():
            previous = Policy(**parameters)
            recalibrated = fit_policy(
                scores,
                normal,
                novelty=previous.novelty,
                specialist=previous.specialist,
                fraction=previous.fraction,
                rate=previous.rate,
            )
            comparisons[name] = asdict(recalibrated)
        updated = system | dict(
            stage="calibrated",
            policy=asdict(policy),
            parent_system=link(system_path),
            calibration_roster=link(roster_path),
            assessment_roster_sha256=link(roster_path)["sha256"],
            comparisons=comparisons,
        )
        if parallel is not None:
            updated["parallel_gap"] = spec.model_dump(mode="json")
            updated["parallel_branch_calibration"] = {
                name: asdict(p) for name, p in branch_policies.items()
            }
            if system["schema_version"] == 3:
                updated["base_policy"] = asdict(branch_policies["gap"])
        verify_system(updated)
        write_json(output / "system.json", updated)
    comparisons = (
        updated["comparisons"]
        if phase == "calibration"
        else system.get("comparisons", {})
    )
    baseline = None
    if "classifier" in comparisons:
        baseline, _ = apply_policy(scores, Policy(**comparisons["classifier"]))
    report = describe_policy(
        scores, policy, labels, families, vehicles, keys, normal, baseline=baseline
    )
    report["comparisons"] = {}
    for name, parameters in comparisons.items():
        comparator = Policy(**parameters)
        report["comparisons"][name] = (
            describe_policy(
                scores,
                comparator,
                labels,
                families,
                vehicles,
                keys,
                normal,
                baseline=baseline,
            )
            if comparator.feasible
            else dict(policy=parameters, status="infeasible")
        )
    report["ranking"] = ranking_report(scores, labels, families, vehicles, keys)
    report.update(
        status="complete",
        phase=phase,
        system=link(output / "system.json")
        if phase == "calibration"
        else link(system_path),
        roster=link(roster_path),
        untouched=all(e.untouched for e in roster.records if e.role == phase),
        thresholds_from=system["stage"]
        if phase == "evaluation"
        else "independent source-vehicle normal calibration",
        exposure={
            key: dict(
                frames=e.count,
                span_seconds=float(e.arrays["times"][-1] - e.arrays["times"][0]),
                verified_normal=e.recording.verified_normal,
            )
            for key, e in records.items()
        },
    )
    if parallel is not None:
        report["parallel_gap"] = (updated if phase == "calibration" else system)[
            "parallel_gap"
        ]
    report["by_relationship"] = {}
    for relationship in sorted(set(relationships)):
        mask = relationships == relationship
        report["by_relationship"][relationship] = describe_policy(
            {
                name: Evidence(e.score[mask], e.supported[mask])
                for name, e in scores.items()
            },
            policy,
            labels[mask],
            families[mask],
            vehicles[mask],
            keys[mask],
            normal[mask],
        )["aggregate"]
    report["normal_exposure_hours"] = (
        sum(
            e["span_seconds"]
            for e in report["exposure"].values()
            if e["verified_normal"]
        )
        / 3600
    )
    report["interpretation"] = (
        "Frozen frame decisions. Empirical FP counts and summed spans do not certify future error rates or define incident alerts."
    )
    report.update(
        runtime_seconds=time.perf_counter() - started,
        peak_host_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        timing_includes_neural_inference=True,
        device=device,
        allocated_parameters={
            name: sum(p.numel() for p in net.parameters())
            for name, net in models.items()
        },
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device)
        if str(device).startswith("cuda")
        else None,
    )
    report["evidence"] = save_evidence(output / "evidence", records, evidence)
    save_decisions(output / "decisions", records, evidence, {"frozen": policy})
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
