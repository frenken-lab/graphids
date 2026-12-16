"""Acquisition-gated frozen and normal-calibrated transfer assessments."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from graphids import event_defaults
from graphids._fs import atomic_write_json, file_hash
from graphids.artifacts import link, verify_link
from graphids.comparison import population_metrics, save_scores, score_recording
from graphids.detection import classifier_threshold
from graphids.exp.comparison import build_neural, load_study


class GraphExecutionLimits(BaseModel):
    """Increased routing guards only; no weights, features or arithmetic change."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    node_capacity: int = Field(default=512, ge=512)
    max_graph_tokens: int = Field(
        default=event_defaults.MAX_GRAPH_TOKENS,
        ge=event_defaults.MAX_GRAPH_TOKENS,
    )

    def apply(self, net):
        for name, value in self.model_dump().items():
            if value < net.hparams[name]:
                raise ValueError("assessment cannot reduce graph execution guards")
        net.hparams.update(self.model_dump())


def transfer_readiness(source, roster, *, mode, axis, corpus_by_dataset):
    """Metadata-only acquisition checks before any target data or weights open.

    Uses the existing AssessmentRoster schema. Unlike detector composition's
    calibration contract, this comparison explicitly permits held-out vehicles'
    independent normal calibration. Model weights and feature profiles stay fixed.
    """
    if mode not in ("frozen", "normal_calibrated"):
        raise ValueError("unsupported transfer mode")
    if axis not in ("vehicle", "corpus"):
        raise ValueError("unsupported holdout axis")
    failures = []
    if source.digest != roster.source_manifest_digest:
        failures.append("source manifest digest differs")
    if not roster.reviewer or not roster.review_evidence:
        failures.append("reviewer and hash-bound acquisition evidence required")
    keys = {r.key for r in source.records}
    if set(roster.source_groups) != keys or any(
        not g or any(not x for x in g) for g in roster.source_groups.values()
    ):
        failures.append("complete source acquisition/replay groups required")
    group_roles, sessions, hashes = {}, {}, set()
    for rec in source.records:
        for group in roster.source_groups.get(rec.key, ()):
            role = "fit" if rec.role.startswith("train_") else "selection"
            if group in group_roles and group_roles[group] != role:
                failures.append("source acquisition crosses fit/selection roles")
            group_roles[group] = role
        sessions[(rec.vehicle, rec.session)] = "source"
        hashes.add(rec.sha256)
    source_vehicles = {r.vehicle for r in source.records}
    source_corpora = {corpus_by_dataset.get(r.dataset) for r in source.records}
    if None in source_corpora:
        failures.append("every source dataset needs a corpus identity")
    seen_keys = set(keys)
    for entry in roster.records:
        rec = entry.recording
        if not all(
            (entry.approved, entry.ingestion_reviewed, entry.prior_use_disclosed)
        ):
            failures.append(f"unapproved provenance/ingestion/use: {rec.key}")
        if not rec.payload_length_verified or not rec.labels_verified:
            failures.append(
                f"verified payload lengths and frame labels required: {rec.key}"
            )
        if rec.key in seen_keys or rec.sha256 in hashes:
            failures.append(f"duplicate/source identity: {rec.key}")
        seen_keys.add(rec.key)
        hashes.add(rec.sha256)
        if not entry.acquisition_groups or any(not x for x in entry.acquisition_groups):
            failures.append(f"acquisition groups required: {rec.key}")
        for group in entry.acquisition_groups:
            if group in group_roles and group_roles[group] != entry.role:
                failures.append(f"acquisition crosses roles: {group}")
            group_roles[group] = entry.role
        session = (rec.vehicle, rec.session)
        if session in sessions and sessions[session] != entry.role:
            failures.append(f"session crosses roles: {rec.key}")
        sessions[session] = entry.role
        known = rec.vehicle in source_vehicles
        if known != (entry.relationship == "known_vehicle"):
            failures.append(f"incorrect vehicle relationship: {rec.key}")
        corpus = corpus_by_dataset.get(rec.dataset)
        if corpus is None:
            failures.append(f"dataset corpus identity required: {rec.key}")
        if axis == "vehicle" and known:
            failures.append(f"held-out vehicle occurs in source: {rec.key}")
        if axis == "corpus" and (corpus in source_corpora or known):
            failures.append(f"held-out corpus/vehicle occurs in source: {rec.key}")
        if entry.role == "calibration":
            if not rec.verified_normal or rec.role != "target_calibration":
                failures.append(
                    f"independent verified-normal calibration required: {rec.key}"
                )
        elif rec.role not in ("target_normal_test", "target_attack_test"):
            failures.append(f"evaluation recording role required: {rec.key}")
        if entry.modality not in ("normal", "injection"):
            failures.append(
                f"frame endpoint requires normal/injection modality: {rec.key}"
            )
        if (
            rec.verified_normal != (entry.modality == "normal")
            or (entry.family == "normal") != rec.verified_normal
        ):
            failures.append(f"normal modality/family/provenance differs: {rec.key}")
    evaluation = [r for r in roster.records if r.role == "evaluation"]
    if (
        not evaluation
        or not any(r.recording.verified_normal for r in evaluation)
        or not any(not r.recording.verified_normal for r in evaluation)
    ):
        failures.append("approved normal and attack evaluation recordings required")
    if mode == "normal_calibrated":
        calibrated = {
            r.recording.vehicle for r in roster.records if r.role == "calibration"
        }
        if {r.recording.vehicle for r in evaluation} - calibrated:
            failures.append(
                "independent normal calibration required for each evaluated vehicle"
            )
    return dict(
        status="not_ready" if failures else "ready", requirements=sorted(set(failures))
    )


def readiness(root, roster_path, mode, axis, corpus_by_dataset=None):
    from graphids.detection_assessment import AssessmentRoster

    cfg, source, _ = load_study(root)
    roster = AssessmentRoster.model_validate_json(roster_path.read_text())
    result = transfer_readiness(
        source,
        roster,
        mode=mode,
        axis=axis,
        corpus_by_dataset=corpus_by_dataset or cfg.corpus_by_dataset,
    )
    return result, roster


def assess(
    root,
    method,
    seed,
    roster_path,
    output,
    mode,
    axis,
    corpus_map,
    device,
    *,
    execution_limits=None,
):
    import torch

    from graphids.data.events import EventRecording, materialize_events

    corpus = json.loads(corpus_map.read_text()) if corpus_map else None
    checked, roster = readiness(root, roster_path, mode, axis, corpus)
    if checked["status"] != "ready":
        raise ValueError(json.dumps(checked))
    for entry in roster.review_evidence:
        verify_link(entry.model_dump())
    limits = None
    if execution_limits is not None:
        limits = GraphExecutionLimits.model_validate_json(execution_limits.read_text())
        if link(execution_limits) not in [
            x.model_dump() for x in roster.review_evidence
        ]:
            raise ValueError("execution limits require predeclared roster evidence")
    cfg, _, _ = load_study(root, verify_data=True)
    if method not in cfg.methods or seed not in cfg.seeds:
        raise ValueError("method/seed absent from frozen study")
    run = root / f"{method}-seed{seed}"
    report = json.loads((run / "report.json").read_text())
    if report["status"] != "complete" or report["study"] != link(root / "study.json"):
        raise ValueError("completed model with matching study required")
    model_path = verify_link(report["model"])
    with np.load(verify_link(report["timing"]), allow_pickle=False) as timing:
        ids, statistics = timing["ids"], timing["statistics"]
    if method == "histogram":
        with model_path.open("rb") as handle:
            net = pickle.load(handle)
    else:
        net = build_neural(method, cfg, ids, statistics, device)
        net.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=False)[
                "state_dict"
            ]
        )
        if limits is not None and method.startswith("graph_mamba"):
            limits.apply(net)
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(
        output / "protocol.json",
        dict(
            mode=mode,
            axis=axis,
            roster=link(roster_path),
            model=report["model"],
            timing=report["timing"],
            source_threshold=report["source_threshold"],
            corpus_by_dataset=corpus or cfg.corpus_by_dataset,
            graph_execution_limits=link(execution_limits)
            if limits is not None
            else None,
        ),
    )
    entries = [
        r
        for r in roster.records
        if r.role == "evaluation" or mode == "normal_calibrated"
    ]
    # Verify all approved file identities before inference; profiles never refit.
    for entry in entries:
        if file_hash(Path(entry.recording.path)) != entry.recording.sha256:
            raise ValueError("assessment file identity differs")
    events = {
        r.recording.key: EventRecording(
            materialize_events(r.recording, Path(cfg.cache_root)), local_context=True
        )
        for r in entries
    }
    calibrated = {}
    if mode == "normal_calibrated":
        for vehicle in sorted({r.recording.vehicle for r in entries}):
            calibration = [
                r
                for r in entries
                if r.role == "calibration" and r.recording.vehicle == vehicle
            ]
            scores = np.concatenate(
                [
                    score_recording(
                        method,
                        net,
                        events[r.recording.key],
                        cfg,
                        ids,
                        statistics,
                        device,
                    )
                    for r in calibration
                ]
            )
            threshold = classifier_threshold(
                scores, math.floor(cfg.normal_fpr * len(scores))
            )
            if threshold is None:
                raise ValueError("insufficient calibration exposure")
            calibrated[vehicle] = threshold
    else:
        calibrated = {r.recording.vehicle: report["source_threshold"] for r in entries}
    atomic_write_json(output / "thresholds.json", calibrated)
    evaluation = {
        r.recording.key: events[r.recording.key]
        for r in entries
        if r.role == "evaluation"
    }
    scores = {
        k: score_recording(method, net, e, cfg, ids, statistics, device)
        for k, e in evaluation.items()
    }
    families = {r.recording.key: r.family for r in entries}
    coverage = save_scores(output / "scores", evaluation, scores)
    atomic_write_json(
        output / "report.json",
        dict(
            status="complete",
            mode=mode,
            axis=axis,
            model=report["model"],
            roster=link(roster_path),
            thresholds=link(output / "thresholds.json"),
            metrics=population_metrics(
                evaluation,
                scores,
                families,
                thresholds=calibrated,
                corpus_by_dataset=corpus or cfg.corpus_by_dataset,
            ),
            coverage=coverage,
            untouched=all(r.untouched for r in entries if r.role == "evaluation"),
        ),
    )
