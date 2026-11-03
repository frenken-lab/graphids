"""Explain saved payload-score tails and isolate timing scope/inference clipping.

python -m scripts.event_score_diagnostics --controls PAYLOAD_CONTROL_ROOT \
    --output NEW_DIRECTORY
Run inside a CPU Slurm allocation. No neural execution or target access.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from graphids.data.context import fit_timing_statistics
from graphids.metrics import frame_metrics
from scripts.event_failure_report import (
    BUDGETS,
    budget_point,
    decisions,
    quantiles,
    read_scores,
)
from scripts.event_payload_control import byte_probabilities, lookup, payload_scores

TIMING_ARMS = ("local_clipped", "local_unclipped", "pooled_clipped", "pooled_unclipped")
BYTE_ARMS = ("byte_marginal", "byte_transition")


def audit_timing_fit(fitted_ids, fitted, saved_ids, saved):
    """Require exact scored tables; permit <=8 ULP only in unscored rows 0/1."""
    if (
        not np.array_equal(fitted_ids, saved_ids)
        or fitted.shape != saved.shape
        or not np.array_equal(fitted[2:], saved[2:])
    ):
        raise ValueError("pooled training fit differs from checkpoint timing buffers")
    delta = np.abs(fitted - saved)
    ulps = np.spacing(np.abs(saved[:2]))
    if not (delta[:2] <= 8 * ulps).all():
        raise ValueError("pooled training fit differs from checkpoint timing buffers")
    return dict(
        ids_exact=True,
        scored_id_tables_exact=True,
        all_statistics_exact=bool(np.array_equal(fitted, saved)),
        max_absolute_difference=float(delta.max()),
        different_cells=int((fitted != saved).sum()),
        unscored_rows=[0, 1],
        unscored_max_ulps=float((delta[:2] / ulps).max()),
        unscored_allowed_ulps=8,
        prediction_tables="unchanged checkpoint buffers",
    )


def timing_scores(events, ids, statistics):
    """Hold fitted scale/center/IQR fixed; change only inference-time clipping."""
    ids, statistics = np.asarray(ids, dtype=np.int64), np.asarray(statistics)
    if (
        statistics.shape != (len(ids) + 2, 4)
        or not np.isfinite(statistics).all()
        or not (statistics[:, [0, 2, 3]] > 0).all()
        or not (np.diff(ids) > 0).all()
    ):
        raise ValueError("invalid frozen timing tables")
    previous = events.previous_rows
    seen = previous >= 0
    gaps = np.where(
        seen, events.arrays["times"] - events.arrays["times"][previous.clip(0)], 0
    )
    if not np.isfinite(gaps).all() or (gaps < 0).any():
        raise ValueError("invalid causal timing gaps")
    position = np.searchsorted(ids, events.arrays["ids"]).clip(0, max(0, len(ids) - 1))
    supported = (
        seen & (ids[position] == events.arrays["ids"])
        if len(ids)
        else np.zeros(events.count, bool)
    )
    index = np.where(supported, position + 2, 1)
    scale, center, spread, clip = statistics[index].T
    clipped = np.where(
        seen, (np.log1p(np.minimum(gaps, clip) / scale) - center) / spread, 0
    )
    unclipped = np.where(seen, (np.log1p(gaps / scale) - center) / spread, 0)
    return dict(
        supported=supported,
        clipped=clipped,
        unclipped=unclipped,
        clip_applied=supported & (gaps > clip),
        gaps=gaps,
    )


def byte_explanations(events, profile, rows, detector):
    """Exact frozen byte probabilities behind a boundary tie, in physical order."""
    rows = np.asarray(rows, dtype=np.int64)
    arrays = events.arrays
    offsets = np.arange(8)[None]
    previous_rows = events.previous_rows[rows]
    valid = offsets < arrays["lengths"][rows, None]
    prior_valid = (previous_rows >= 0)[:, None] & (
        offsets < arrays["lengths"][previous_rows.clip(0), None]
    )
    previous = np.where(
        prior_valid, arrays["payload"][previous_rows.clip(0)].astype(np.int64), -1
    )
    current = arrays["payload"][rows]
    positions = arrays["ids"][rows, None] * 8 + offsets
    marginal, transition, totals, contexts = byte_probabilities(
        profile, positions, previous, current
    )
    probability = marginal if detector == "byte_marginal" else transition
    marginal_counts = lookup(
        profile["marginal_keys"], profile["marginal_counts"], positions * 256 + current
    )
    pair_counts = np.where(
        prior_valid,
        lookup(
            profile["transition_keys"],
            profile["transition_counts"],
            (positions * 256 + previous.clip(0)) * 256 + current,
        ),
        0,
    )
    counts = dict(
        rows=len(rows),
        unseen_current_value_frames=int(((marginal_counts == 0) & valid).any(-1).sum()),
        missing_or_unseen_context_frames=int(((contexts == 0) & valid).any(-1).sum()),
        fully_unseen_current_payload_frames=int(
            ((marginal_counts == 0) | ~valid).all(-1).sum()
        ),
    )
    scores = -(np.log(probability) * valid).sum(-1) / valid.sum(-1).clip(1)
    examples = []
    for j, row in enumerate(rows[:3]):
        examples.append(
            dict(
                row=int(row),
                timestamp=float(arrays["times"][row]),
                can_id=f"{int(arrays['ids'][row]):X}",
                payload=arrays["payload"][row, : arrays["lengths"][row]]
                .tobytes()
                .hex(),
                recomputed_score=float(scores[j]),
                bytes=[
                    dict(
                        offset=int(p),
                        current=int(current[j, p]),
                        previous=int(previous[j, p]) if prior_valid[j, p] else None,
                        position_training_count=int(totals[j, p]),
                        marginal_value_count=int(marginal_counts[j, p]),
                        transition_context_count=int(contexts[j, p]),
                        pair_count=int(pair_counts[j, p]),
                        probability=float(probability[j, p]),
                        nll=float(-np.log(probability[j, p])),
                    )
                    for p in np.flatnonzero(valid[j])
                ],
            )
        )
    return counts, examples, scores


def tail_attribution(normals, controls, profiles, detector, point):
    """Attribute the whole excluded tie; never split it to spend an allowance."""
    boundary = float(np.nextafter(point["threshold"], -np.inf))
    groups, above, tied = [], 0, 0
    for key, events in normals.items():
        score, support = controls[key][detector], controls[key]["byte_supported"]
        above += int((support & (score >= point["threshold"])).sum())
        rows = np.flatnonzero(support & (score == boundary))
        tied += len(rows)
        for can_id in np.unique(events.arrays["ids"][rows]):
            selected = rows[events.arrays["ids"][rows] == can_id]
            counts, examples, recomputed = byte_explanations(
                events, profiles[events.recording.vehicle], selected, detector
            )
            np.testing.assert_array_equal(recomputed, score[selected])
            groups.append(
                dict(
                    recording=key,
                    vehicle=events.recording.vehicle,
                    can_id=f"{int(can_id):X}",
                    **counts,
                    examples=examples,
                )
            )
    if above != point["achieved_fp"] or above + tied <= point["allowed_fp"]:
        raise ValueError("boundary tie does not explain the conservative budget")
    return dict(
        **point,
        excluded_tie_score=boundary,
        excluded_tie_rows=tied,
        fp_if_entire_tie_included=above + tied,
        by_id=sorted(groups, key=lambda g: (-g["rows"], g["recording"], g["can_id"])),
    )


def id_score_scales(training, normals, controls, profiles):
    """Training scores are in-sample diagnostics, never operating thresholds."""
    groups = {}
    for phase, recordings in (("training", training), ("validation", normals.values())):
        for events in recordings:
            vehicle = events.recording.vehicle
            values = (
                payload_scores(events, profiles)
                if phase == "training"
                else controls[events.recording.key]
            )
            for can_id in np.unique(events.arrays["ids"]):
                mask = events.arrays["ids"] == can_id
                support = mask & values["byte_supported"]
                entry = groups.setdefault(
                    (vehicle, int(can_id)),
                    {
                        p: dict(rows=0, scored=0, values={n: [] for n in BYTE_ARMS})
                        for p in ("training", "validation")
                    },
                )[phase]
                entry["rows"] += int(mask.sum())
                entry["scored"] += int(support.sum())
                for name in BYTE_ARMS:
                    entry["values"][name].append(values[name][support])
    result = []
    for (vehicle, can_id), group in sorted(groups.items()):
        entry = dict(vehicle=vehicle, can_id=f"{can_id:X}")
        for phase, value in group.items():
            entry[phase] = dict(rows=value["rows"], scored=value["scored"], scores={})
            for name in BYTE_ARMS:
                values = (
                    np.concatenate(value["values"][name])
                    if value["values"][name]
                    else np.empty(0)
                )
                entry[phase]["scores"][name] = quantiles(values)
        result.append(entry)
    return result


def summarize(scores, supported, labels, points):
    return {
        name: dict(
            supported_metrics=frame_metrics(values[supported], labels[supported]),
            at_normal_budgets=[
                decisions(values, supported, labels, p) for p in points[name]
            ],
        )
        for name, values in scores.items()
    }


def diagnose(
    dm,
    score_directory,
    previous,
    previous_directory,
    pooled_ids,
    pooled_statistics,
    *,
    output=None,
):
    events = dm.event_recordings
    if any(
        e.recording.role not in ("train_query", "val_query") for e in events.values()
    ):
        raise ValueError("source query recordings required")
    for record in events.values():
        labels, times = record.arrays["labels"], record.arrays["times"]
        if (
            not np.isin(labels, [-1, 0, 1]).all()
            or not np.isfinite(times).all()
            or (np.diff(times) < 0).any()
        ):
            raise ValueError("invalid reviewed labels/clock")
        if record.recording.verified_normal and not (labels == 0).all():
            raise ValueError("verified-normal recording contains nonnormal labels")
    pooled_fit_ids, pooled_fit_statistics = fit_timing_statistics(
        events.values(), min_support=previous["min_support"]
    )
    fit_audit = audit_timing_fit(
        pooled_fit_ids, pooled_fit_statistics, pooled_ids, pooled_statistics
    )
    validation = {k: e for k, e in events.items() if e.recording.role == "val_query"}
    normals = {k: e for k, e in validation.items() if e.recording.verified_normal}
    if not normals or list(normals) != previous["normal_budget_recordings"]:
        raise ValueError("normal budget cohort changed")
    saved, coverage = read_scores(score_directory, events, set(validation))
    if coverage != previous["coverage"]:
        raise ValueError("validation coverage changed")
    payload_profiles = {}
    for vehicle, profile in previous["payload_control"]["profiles"].items():
        with np.load(previous_directory / profile["file"]) as arrays:
            payload_profiles[vehicle] = {name: arrays[name] for name in arrays.files}
    scores, masks, native, signed, clipping, byte_controls, artifacts = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    for key, record in validation.items():
        profile = previous["profiles"].get(record.recording.vehicle)
        local = timing_scores(
            record,
            profile["timing_ids"] if profile else [],
            profile["timing_statistics"] if profile else [[1, 0, 1, 1]] * 2,
        )
        if profile is None:
            local["supported"][:] = False
        pooled = timing_scores(record, pooled_ids, pooled_statistics)
        native[key] = dict(local=local["supported"], pooled=pooled["supported"])
        clipping[key] = dict(local=local["clip_applied"], pooled=pooled["clip_applied"])
        masks[key] = local["supported"] & pooled["supported"]
        signed[key] = {
            f"{scope}_{mode}": value[mode]
            for scope, value in (("local", local), ("pooled", pooled))
            for mode in ("clipped", "unclipped")
        }
        scores[key] = dict(original=saved[key]["original"]) | {
            name: np.abs(values) for name, values in signed[key].items()
        }
        with np.load(
            previous_directory / previous["control_artifacts"][key]["file"]
        ) as archive:
            np.testing.assert_array_equal(local["supported"], archive["gap_supported"])
            np.testing.assert_array_equal(
                np.where(local["supported"], np.abs(local["clipped"]), 0),
                archive["gap"],
            )
            if key in normals:
                byte_controls[key] = {
                    n: archive[n] for n in (*BYTE_ARMS, "byte_supported")
                }
        if output is not None:
            path = output / f"timing-{len(artifacts):02d}.npz"
            np.savez_compressed(
                path,
                **{n: np.where(masks[key], scores[key][n], 0) for n in TIMING_ARMS},
                common_supported=masks[key],
                local_supported=local["supported"],
                pooled_supported=pooled["supported"],
                local_clip_applied=local["clip_applied"],
                pooled_clip_applied=pooled["clip_applied"],
                gap_seconds=local["gaps"],
            )
            artifacts[key] = dict(
                file=path.name, source_digest=record.digest, rows=record.count
            )
    normal_support = np.concatenate([masks[k] for k in normals])
    points = {
        name: [
            budget_point(
                np.concatenate([scores[k][name] for k in normals]), normal_support, rate
            )
            for rate in BUDGETS
        ]
        for name in ("original", *TIMING_ARMS)
    }
    groups = {}
    for key, record in validation.items():
        labels, support = record.arrays["labels"], masks[key]
        entry = dict(
            rows=record.count,
            positives=int((labels == 1).sum()),
            negatives=int((labels == 0).sum()),
            unknown=int((labels < 0).sum()),
            detectors=summarize(scores[key], support, labels, points),
            native_support={
                scope: dict(
                    rows=int(mask.sum()),
                    positives=int((mask & (labels == 1)).sum()),
                    negatives=int((mask & (labels == 0)).sum()),
                    unknown=int((mask & (labels < 0)).sum()),
                )
                for scope, mask in native[key].items()
            },
            common_clip_counts={
                scope: dict(
                    positive=int((mask & support & (labels == 1)).sum()),
                    negative=int((mask & support & (labels == 0)).sum()),
                )
                for scope, mask in clipping[key].items()
            },
            positive_ids={},
        )
        for can_id in np.unique(record.arrays["ids"][labels == 1]):
            mask = record.arrays["ids"] == can_id
            positive = mask & (labels == 1) & support
            entry["positive_ids"][f"{int(can_id):X}"] = dict(
                positives=int((mask & (labels == 1)).sum()),
                common_supported_positives=int(positive.sum()),
                clipped_positives={
                    scope: int((clipped & positive).sum())
                    for scope, clipped in clipping[key].items()
                },
                signed_positive_gap={
                    name: quantiles(values[positive])
                    for name, values in signed[key].items()
                },
                detectors=summarize(
                    {n: v[mask] for n, v in scores[key].items()},
                    support[mask],
                    labels[mask],
                    points,
                ),
            )
        groups[key] = entry
    labels = np.concatenate([e.arrays["labels"] for e in validation.values()])
    aggregate = summarize(
        {
            n: np.concatenate([s[n] for s in scores.values()])
            for n in ("original", *TIMING_ARMS)
        },
        np.concatenate(list(masks.values())),
        labels,
        points,
    )
    for name, value in aggregate.items():
        aps = [
            e["detectors"][name]["supported_metrics"]["frame_ap"]
            for e in groups.values()
            if "frame_ap" in e["detectors"][name]["supported_metrics"]
        ]
        value.update(
            recording_macro_ap=float(np.mean(aps)) if aps else None,
            macro_recordings=len(aps),
        )
    tails = {}
    for name in BYTE_ARMS:
        normal_scores = np.concatenate([byte_controls[k][name] for k in normals])
        support = np.concatenate([byte_controls[k]["byte_supported"] for k in normals])
        for rate, old in zip(
            BUDGETS, previous["normal_budget_points"][name], strict=True
        ):
            if budget_point(normal_scores, support, rate) != old:
                raise ValueError("saved payload normal budget does not reproduce")
        tails[name] = [
            tail_attribution(normals, byte_controls, payload_profiles, name, p)
            for p in previous["normal_budget_points"][name]
        ]
    training = [
        e
        for e in events.values()
        if e.recording.role == "train_query"
        and e.recording.verified_normal
        and e.recording.payload_length_verified
    ]
    return dict(
        status="finished",
        created_at=datetime.now(UTC).isoformat(),
        coverage=coverage,
        interpretation="Source selection-data diagnosis, not independent calibration or an architecture quality fit. Reserved target data remain closed.",
        timing_protocol="Four controls vary table scope (vehicle-local vs checkpoint-pooled) and inference clipping only. All use the identical intersection of supported predecessor rows; first/unsupported rows remain budgeted misses. Frozen scales, centers and IQRs remain fitted with the historical training clip; unclipped means removing only the query transform's upper clamp. Thresholds use only verified-normal selection-validation frames, with full normal exposure denominators and conservative ties. Original classifier is rescored on the same intersection. Native scope support counts are reported separately.",
        tail_protocol="All payload scores/counts are frozen inputs from the completed control run. The boundary tie is the adjacent score below the conservative threshold; every tied row is attributed by capture/vehicle/ID, with exact byte-count explanations. Per-ID training score quantiles are in-sample diagnostics and cannot calibrate a future error rate. No new payload profile or transform is fitted; timing budget thresholds are diagnostic and are not installed as operating points.",
        pooled_timing_fit_matches_checkpoint=True,
        pooled_timing_fit_audit=fit_audit,
        local_gap_reproduction=True,
        normal_budget_recordings=list(normals),
        normal_budget_points=points,
        timing_aggregate=aggregate,
        timing_by_recording=groups,
        timing_artifacts=artifacts,
        payload_tail=tails,
        payload_id_scales=id_score_scales(
            training, normals, byte_controls, payload_profiles
        ),
        pooled_timing_profile=dict(
            ids=np.asarray(pooled_ids).tolist(),
            statistics=np.asarray(pooled_statistics).tolist(),
        ),
    )


def markdown(report):
    lines = [
        "# Score-tail and timing-scope diagnosis",
        "",
        report["interpretation"],
        "",
        report["timing_protocol"],
        "",
        report["tail_protocol"],
        "",
        "## Common-support timing AP",
        "",
        "| Capture | Original | Local clipped | Local unclipped | Pooled clipped | Pooled unclipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def ap(detector):
        value = detector["supported_metrics"].get("frame_ap")
        return f"{value:.6f}" if value is not None else "undefined"

    for key, entry in report["timing_by_recording"].items():
        lines.append(
            f"| {key} | "
            + " | ".join(ap(entry["detectors"][n]) for n in ("original", *TIMING_ARMS))
            + " |"
        )
    lines += [
        "",
        "## Blocking normal payload-score ties",
        "",
        "| Detector | Allowed FPR | Achieved FP | Excluded tie rows | FP including tie | Largest tie group |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, points in report["payload_tail"].items():
        for point in points:
            group = point["by_id"][0]
            lines.append(
                f"| {name} | {point['requested_fpr']:g} | {point['achieved_fp']} | {point['excluded_tie_rows']} | {point['fp_if_entire_tie_included']} | {group['recording']} ID {group['can_id']}: {group['rows']} |"
            )
    lines += [
        "",
        "Full per-ID byte probabilities, train/validation score scales, signed timing deviations, native/common support and budgeted decisions are in report.json; full timing predictions are in timing-*.npz.",
        "",
    ]
    return "\n".join(lines)


def main():
    import torch

    from graphids.exp.config import ExperimentConfig
    from graphids.exp.run import build_component
    from graphids.exp.slurm import dependency_versions, file_hash
    from scripts.event_model_gate import source_provenance

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source diagnosis inside a CPU Slurm allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    previous_path = args.controls / "analysis/report.json"
    previous = json.loads(previous_path.read_text())
    audit = json.loads((args.controls / "artifact-audit.json").read_text())
    if (
        previous["status"] != "finished"
        or audit["status"] != "passed"
        or file_hash(previous_path) != audit["report_sha256"]
    ):
        raise ValueError("payload control report incomplete or changed")
    input_files = {str(previous_path): file_hash(previous_path)}
    for collection in ("control_sha256", "payload_profile_sha256"):
        for name, digest in previous["provenance"][collection].items():
            path = args.controls / "analysis" / name
            if file_hash(path) != digest:
                raise ValueError(f"saved control artifact changed: {path}")
            input_files[str(path)] = digest
    for name, digest in previous["provenance"]["inputs"].items():
        if file_hash(Path(name)) != digest:
            raise ValueError(f"saved pilot input changed: {name}")
        input_files[name] = digest
    preparation = json.loads((args.controls / "preparation.json").read_text())
    pilot = Path(preparation["pilot"])
    pilot_receipt = json.loads((pilot / "pilot/pilot.json").read_text())
    cfg = ExperimentConfig.from_yaml(pilot / "pilot/configuration.yml")
    dm = build_component(cfg.config["data"])
    dm.setup()
    if (
        dm.manifest.digest != previous["provenance"]["source_manifest_digest"]
        or dm.manifest.digest != pilot_receipt["source_manifest_digest"]
    ):
        raise ValueError("source manifest identity changed")
    checkpoint = torch.load(
        pilot_receipt["checkpoint"], map_location="cpu", weights_only=False
    )
    report = diagnose(
        dm,
        pilot / "pilot/scores",
        previous,
        args.controls / "analysis",
        checkpoint["state_dict"]["timing_ids"].numpy(),
        checkpoint["state_dict"]["timing_statistics"].numpy(),
        output=args.output,
    )
    git_head, diff, hashes = source_provenance(Path(__file__).resolve().parents[1])
    report["provenance"] = dict(
        git_head=git_head,
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        source_manifest_digest=dm.manifest.digest,
        inputs=input_files,
        source_hashes=hashes,
        dependency_versions=dependency_versions(),
        timing_sha256={p.name: file_hash(p) for p in args.output.glob("timing-*.npz")},
    )
    for name, value in (
        ("report.json", report),
        ("source-manifest.json", asdict(dm.manifest)),
    ):
        (args.output / name).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    (args.output / "working-tree.diff").write_bytes(diff)
    (args.output / "report.md").write_text(markdown(report))
    print(f"Complete: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
