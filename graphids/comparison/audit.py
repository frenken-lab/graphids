"""Read-only input tracing and bounded replay of an observed transfer study.

Receipts describe verification and covariate differences, never target tuning or
acquisition independence. Existing caches and score files are opened read-only.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from graphids._fs import atomic_write_json
from graphids.artifacts import link, verify_link
from graphids.data.recordings import Recording

METHODS = ("graph_mamba", "gru", "histogram")


def prepare_audit(study, assessment, ingestion, source_audit, protocol, output):
    """Bind original inputs and predeclare deterministic diagnostic coverage."""
    from graphids.comparison.assessment import readiness
    from graphids.comparison.study import load_study

    if output.exists():
        raise FileExistsError(output)
    cfg, manifest, frozen = load_study(study)
    locked = json.loads(protocol.read_text())
    if locked["study"] != link(study / "study.json"):
        raise ValueError("audit protocol differs from source study")
    source_receipt = json.loads(source_audit.read_text())
    if (
        source_receipt["status"] != "complete"
        or source_receipt["manifest_sha256"]
        != link(study / "source-manifest.json")["sha256"]
    ):
        raise ValueError("fresh complete source upstream audit required")
    source_proofs = source_receipt["query_recordings"]
    if set(source_proofs) != set(frozen["caches"]):
        raise ValueError("source upstream coverage differs from locked study")
    review = json.loads(ingestion.read_text())
    if review["status"] != "complete_format_review_only" or review["errors"]:
        raise ValueError("complete publisher ingestion review required")
    originals = {r["canonical"]["path"]: r for r in review["records"]}
    roster_path = assessment / "assessment-roster.json"
    roster = json.loads(roster_path.read_text())
    if roster["source_manifest_digest"] != manifest.digest:
        raise ValueError("target roster/source study differ")
    retained = json.loads((assessment / "cache-inputs.json").read_text())
    records = []
    if not roster["records"]:
        raise ValueError("nonempty original target roster required")
    for rec in manifest.records:
        cache = frozen["caches"][rec.key]
        if rec.sha256 != source_proofs[rec.key]["sha256"]:
            raise ValueError("source upstream canonical identity differs")
        records.append(
            dict(
                population="source",
                recording=asdict(rec),
                cache=cache["path"],
                count=cache["count"],
                cache_artifacts=cache["artifacts"],
                original=None,
                scores={},
            )
        )
    for entry in roster["records"]:
        if entry["role"] != "evaluation" or not entry["approved"]:
            raise ValueError("audit requires original approved evaluation-only roster")
        rec = Recording(**entry["recording"])
        original = originals[rec.path]
        if original["canonical"]["sha256"] != rec.sha256:
            raise ValueError("publisher/canonical identity differs")
        cache = retained["records"][rec.key]
        metadata = json.loads(verify_link(cache["metadata"]).read_text())
        records.append(
            dict(
                population="target",
                recording=asdict(rec),
                cache=str(Path(cache["metadata"]["path"]).parent),
                count=metadata["count"],
                cache_artifacts=[cache["metadata"], *cache["arrays"]],
                original=original["raw"],
                scores={},
            )
        )
    by_key = {r["recording"]["key"]: r for r in records}
    if len(by_key) != len(records):
        raise ValueError("duplicate source/target recording keys")
    models = {}
    for model in locked["models"]:
        method = model["method"]
        if method not in METHODS or method in models:
            raise ValueError("exact original three-method model roster required")
        source_report = json.loads(verify_link(model["report"]).read_text())
        if (
            source_report["status"] != "complete"
            or source_report["study"] != locked["study"]
            or source_report["method"] != method
            or source_report["seed"] != model["seed"]
            or source_report["model"] != model["model"]
            or source_report["timing"] != model["timing"]
            or source_report["source_threshold"] != model["source_threshold"]
        ):
            raise ValueError("source checkpoint/timing/threshold lock differs")
        target_report_path = assessment / f"assessment-frozen-{method}" / "report.json"
        target = json.loads(target_report_path.read_text())
        bound_path = target_report_path.parent / "protocol.json"
        bound = json.loads(bound_path.read_text())
        ready, _ = readiness(
            study, roster_path, "frozen", target["axis"], bound["corpus_by_dataset"]
        )
        if ready["status"] != "ready":
            raise ValueError(f"original frozen assessment is not ready: {ready}")
        if (
            target["status"] != "complete"
            or target["mode"] != "frozen"
            or target["model"] != model["model"]
            or target["roster"] != link(roster_path)
            or bound["roster"] != target["roster"]
            or bound["model"] != model["model"]
            or bound["mode"] != "frozen"
            or bound["axis"] != target["axis"]
            or bound["timing"] != model["timing"]
            or bound["source_threshold"] != model["source_threshold"]
        ):
            raise ValueError("target assessment differs from original locks")
        thresholds = json.loads(verify_link(target["thresholds"]).read_text())
        if any(value != model["source_threshold"] for value in thresholds.values()):
            raise ValueError("target threshold differs from frozen source threshold")
        for population, coverage in (
            (
                "source",
                json.loads(verify_link(source_report["score_index"]).read_text())[
                    "records"
                ],
            ),
            ("target", target["coverage"]),
        ):
            expected = {
                r["recording"]["key"]
                for r in records
                if r["population"] == population
                and (population == "target" or r["recording"]["role"] == "val_query")
            }
            if (
                len(coverage) != len(expected)
                or {r["recording"] for r in coverage} != expected
            ):
                raise ValueError(
                    "saved score coverage differs from declared population"
                )
            for row in coverage:
                if row["row_start"] != 0:
                    raise ValueError(
                        "saved score coverage must start at physical row zero"
                    )
                by_key[row["recording"]]["scores"][method] = row
        models[method] = dict(
            **model,
            target_report=link(target_report_path),
            target_protocol=link(bound_path),
            execution_limits=bound.get("graph_execution_limits"),
        )
    if set(models) != set(METHODS):
        raise ValueError("all three original models required")
    result = dict(
        schema_version=1,
        purpose="Post-assessment input verification and descriptive covariate audit; no selection or calibration",
        study=link(study / "study.json"),
        protocol=link(protocol),
        source_upstream=link(source_audit),
        ingestion_review=link(ingestion),
        roster=link(roster_path),
        cache_receipt=link(assessment / "cache-inputs.json"),
        models=models,
        records=records,
        chunk_events=cfg.chunk_events,
        acceptance=dict(
            cache="Every physical canonical field exact; target publisher rows exact after declared seconds parsing",
            feature_atol=2e-7,
            feature_rtol=1e-6,
            replay="Exact float32 saved scores and source-threshold decisions on two original prefix chunks per scored recording; no tolerance",
        ),
        sampling=dict(
            distribution_rows_per_recording=65536,
            basis="Deterministic equally spaced physical rows including both endpoints; descriptive per-recording quantiles, not population-weighted estimates",
            feature_span=128,
            feature_starts="Recording start, original chunk boundary minus one, midpoint and final span",
            replay_chunks=2,
        ),
        implementation={
            f"graphids/{name}": link(Path(__file__).resolve().parents[1] / name)
            for name in (
                "comparison/audit.py",
                "data/verify.py",
                "data/frame_features.py",
                "data/events.py",
                "data/recordings.py",
                "data/mirgu.py",
                "detection/profiles.py",
                "models/event_graph_mamba.py",
                "models/causal_gru.py",
                "comparison/execution.py",
                "comparison/study.py",
            )
        },
    )
    atomic_write_json(output, result, allow_nan=False)
    return result


def load_plan(path):
    plan = json.loads(path.read_text())
    if plan["schema_version"] != 1:
        raise ValueError("unsupported audit plan")
    for name in (
        "study",
        "protocol",
        "source_upstream",
        "ingestion_review",
        "roster",
        "cache_receipt",
    ):
        verify_link(plan[name])
    for name, entry in plan["implementation"].items():
        verify_link(entry)
        if (
            link(Path(__file__).resolve().parents[2] / name)["sha256"]
            != entry["sha256"]
        ):
            raise ValueError(f"active audit implementation differs: {name}")
    return plan


def publisher_rows(path):
    """Read original integer-microsecond CAN-MIRGU fields without label overrides."""
    from graphids.data.mirgu import parse_frame

    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            frame = parse_frame(raw, number)
            yield dict(
                time=frame.time_us / 1_000_000,
                id=f"{frame.arbitration_id:X}",
                data=frame.payload,
                label=frame.label,
            )


def quantiles(values):
    return (
        dict(
            zip(
                ("min", "p01", "median", "p99", "max"),
                map(float, np.quantile(values, (0, 0.01, 0.5, 0.99, 1))),
                strict=True,
            )
        )
        if len(values)
        else None
    )


def input_distribution(events, ids, statistics, *, limit=65536):
    """Fixed evenly spaced rows; predecessor lookups use the full recording."""
    from graphids.detection.profiles import normalize_gaps

    rows = np.linspace(0, events.count - 1, min(limit, events.count), dtype=np.int64)
    arrays = events.arrays
    times, event_ids = arrays["times"][rows], arrays["ids"][rows]
    previous = events.previous_rows[rows]
    seen = previous >= 0
    gaps = np.where(seen, times - arrays["times"][previous.clip(0)], 0)
    timing = normalize_gaps(event_ids, gaps, seen, ids, statistics)
    return dict(
        frames=events.count,
        sampled_frames=len(rows),
        duration_seconds=float(arrays["times"][-1] - arrays["times"][0]),
        elapsed_seconds=quantiles(times - arrays["times"][0]),
        bus_gap_seconds=quantiles(times - arrays["times"][np.maximum(rows - 1, 0)]),
        same_id_gap_seconds=quantiles(gaps[seen]),
        normalized_gap=quantiles(timing["normalized_gap"][seen]),
        first_seen_fraction=float((~seen).mean()),
        fitted_id_absent_fraction=float((~np.isin(event_ids, ids)).mean()),
        timing_fallback_fraction=float(timing["timing_fallback"].mean()),
        timing_clipped_fraction=float(timing["timing_clipped"].mean()),
        payload_lengths={
            str(int(k)): int(v)
            for k, v in zip(
                *np.unique(arrays["lengths"][rows], return_counts=True), strict=True
            )
        },
        distinct_ids=int(len(np.unique(arrays["ids"]))),
    )


def feature_parity(events, net, ids, statistics, chunk_events, *, device="cpu"):
    """Compare independent CPU/Torch features at fixed physical spans."""
    from graphids.data.frame_features import frame_features

    length = min(128, events.count)
    starts = sorted(
        {
            0,
            min(chunk_events - 1, events.count - length),
            max(0, events.count // 2 - length // 2),
            events.count - length,
        }
    )
    largest = 0.0
    for start in starts:
        stop = start + length
        actual = frame_features(events, start, stop, ids, statistics)
        expected = (
            net.fields(events.batch(start, stop).to(device))[0].detach().cpu().numpy()
        )
        if (
            not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
            or actual.shape != (length, 51)
            or expected.shape != actual.shape
        ):
            raise ValueError(f"{events.recording.key}: invalid frame features")
        if not np.allclose(actual, expected, atol=2e-7, rtol=1e-6):
            raise ValueError(
                f"{events.recording.key}: NumPy/Torch frame features differ at {start}"
            )
        largest = max(largest, float(np.max(np.abs(actual - expected))))
    return dict(
        status="passed",
        spans=[dict(row_start=start, count=length) for start in starts],
        maximum_absolute_difference=largest,
        device=device,
    )


def audit_record(row, models, cfg, chunk_events):
    from graphids.comparison.execution import load_scores
    from graphids.comparison.study import build_neural
    from graphids.data.events import EventRecording
    from graphids.data.verify import verify_recording

    rec = Recording(**row["recording"])
    for entry in row["cache_artifacts"]:
        verify_link(entry)
    events = EventRecording(Path(row["cache"]), local_context=True)
    if events.count != row["count"]:
        raise ValueError("cache count differs from audit declaration")
    original = verify_link(row["original"]) if row["original"] else None
    if original and rec.timestamp_unit != "seconds":
        raise ValueError("CAN-MIRGU publisher audit requires declared seconds")
    verification = verify_recording(
        events,
        expected_recording=rec,
        original_rows=publisher_rows(original) if original else None,
    )
    distributions, parity = {}, {}
    for method, model in models.items():
        with np.load(verify_link(model["timing"]), allow_pickle=False) as table:
            ids, statistics = table["ids"], table["statistics"]
        distributions[method] = input_distribution(events, ids, statistics)
        if method == "graph_mamba":
            # Only deterministic field construction runs here, with saved timing
            # buffers. CPU execution uses no Mamba scan or learned predictions.
            net = build_neural(
                method,
                cfg.model_copy(update={"graph_backend": "reference"}),
                ids,
                statistics,
                "cpu",
            )
            parity[method] = feature_parity(events, net, ids, statistics, chunk_events)
    for coverage in row["scores"].values():
        values = load_scores(coverage, events)
        if np.any((values < 0) | (values > 1)):
            raise ValueError("finite aligned float32 probability scores required")
    for entry in row["cache_artifacts"]:
        verify_link(entry)
    if original:
        verify_link(row["original"])
    return dict(
        recording=rec.key,
        population=row["population"],
        role=rec.role,
        verified_normal=rec.verified_normal,
        verification=verification,
        distributions=distributions,
        feature_parity=parity,
        score_methods_checked=sorted(row["scores"]),
    )


def audit_inputs(plan_path, output, *, workers=4):
    """Verify complete declared coverage; retain progress and failures separately."""
    from graphids.comparison.study import load_study

    if workers < 1:
        raise ValueError("positive worker count required")
    if output.exists():
        raise FileExistsError(output)
    plan = load_plan(plan_path)
    cfg, _, _ = load_study(Path(plan["study"]["path"]).parent)
    result = dict(
        status="running",
        plan=link(plan_path),
        records=[],
        errors=[],
        target_predictions=0,
    )
    atomic_write_json(output, result, allow_nan=False)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        pending = {
            executor.submit(
                audit_record, row, plan["models"], cfg, plan["chunk_events"]
            ): row
            for row in plan["records"]
        }
        for future in as_completed(pending):
            row = pending[future]
            try:
                receipt = future.result()
            except Exception as error:
                result["errors"].append(
                    dict(recording=row["recording"]["key"], error=repr(error))
                )
                print("Failed", row["recording"]["key"], repr(error), flush=True)
            else:
                result["records"].append(receipt)
                print(
                    "Verified",
                    receipt["recording"],
                    receipt["verification"]["frames"],
                    flush=True,
                )
            atomic_write_json(output, result, allow_nan=False)
    result["records"].sort(key=lambda r: (r["population"], r["recording"]))
    result.update(
        status="failed" if result["errors"] else "passed",
        frames=sum(r["verification"]["frames"] for r in result["records"]),
        coverage="Every declared canonical/cache row; original publisher rows additionally checked for all target recordings. Source publisher correspondence is bound by the separate fresh upstream audit.",
    )
    atomic_write_json(output, result, allow_nan=False)
    if result["errors"]:
        raise ValueError(
            f"input audit failed for {len(result['errors'])} recordings; see {output}"
        )
    return result


def replay_prefixes(plan_path, output, *, device):
    """Replay two original chunks from each recording's true reset boundary."""
    from graphids.comparison.assessment import GraphExecutionLimits
    from graphids.comparison.execution import load_scores, score_recording
    from graphids.comparison.study import load_model, load_study
    from graphids.data.events import EventRecording
    from graphids.data.recordings import recording_digest

    if output.exists():
        raise FileExistsError(output)
    plan = load_plan(plan_path)
    cfg, _, _ = load_study(Path(plan["study"]["path"]).parent)
    methods = ("histogram",) if device == "cpu" else ("graph_mamba", "gru")
    result = dict(
        status="running",
        plan=link(plan_path),
        device=device,
        methods=list(methods),
        records=[],
        new_full_assessments=0,
    )
    atomic_write_json(output, result, allow_nan=False)
    try:
        for method in methods:
            model = plan["models"][method]
            net, ids, statistics = load_model(
                method, cfg, model["model"], model["timing"], device
            )
            if method == "histogram":
                if not np.array_equal(net.classes_, [0, 1]):
                    raise ValueError("histogram positive-class order differs")
            elif model["execution_limits"] and method == "graph_mamba":
                GraphExecutionLimits.model_validate_json(
                    verify_link(model["execution_limits"]).read_text()
                ).apply(net)
            for row in plan["records"]:
                if method not in row["scores"]:
                    continue
                for entry in row["cache_artifacts"]:
                    verify_link(entry)
                events = EventRecording(Path(row["cache"]), local_context=True)
                rec = Recording(**row["recording"])
                coverage = row["scores"][method]
                if (
                    events.digest != recording_digest(rec)
                    or recording_digest(events.recording) != events.digest
                ):
                    raise ValueError("replay cache/physical-row identity differs")
                saved = load_scores(coverage, events)
                count = min(
                    events.count, plan["sampling"]["replay_chunks"] * cfg.chunk_events
                )
                actual = score_recording(
                    method, net, events, cfg, ids, statistics, device, row_limit=count
                )
                threshold = model["source_threshold"]
                changed = int(np.count_nonzero(actual != saved[:count]))
                decisions = int(
                    np.count_nonzero(
                        (actual >= threshold) != (saved[:count] >= threshold)
                    )
                )
                maximum = float(np.max(np.abs(actual - saved[:count])))
                if changed or decisions:
                    raise ValueError(
                        f"{method}/{events.recording.key}: prefix replay differs: {changed} scores, {decisions} decisions, max {maximum}"
                    )
                parity = (
                    feature_parity(
                        events, net, ids, statistics, cfg.chunk_events, device=device
                    )
                    if method == "graph_mamba"
                    else None
                )
                result["records"].append(
                    dict(
                        method=method,
                        recording=events.recording.key,
                        population=row["population"],
                        frames=count,
                        changed_scores=changed,
                        changed_decisions=decisions,
                        maximum_absolute_difference=maximum,
                        feature_parity=parity,
                    )
                )
                atomic_write_json(output, result, allow_nan=False)
                print("Replayed", method, events.recording.key, count, flush=True)
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", error=repr(error))
        raise
    finally:
        atomic_write_json(output, result, allow_nan=False)
    return result


def summarize_audit(plan_path, inputs, cpu_replay, cuda_replay, output):
    """Close full input coverage and bounded replay; never infer a failure cause."""
    if output.exists():
        raise FileExistsError(output)
    plan = load_plan(plan_path)
    receipts = [json.loads(p.read_text()) for p in (inputs, cpu_replay, cuda_replay)]
    if any(r["status"] != "passed" or r["plan"] != link(plan_path) for r in receipts):
        raise ValueError("successful receipts from the same audit plan required")
    verified, tree, neural = receipts
    rows = verified["records"]
    expected = {r["recording"]["key"] for r in plan["records"]}
    if len(rows) != len(expected) or {r["recording"] for r in rows} != expected:
        raise ValueError("complete physical input coverage required")
    planned = {r["recording"]["key"]: r for r in plan["records"]}
    for row in rows:
        target = planned[row["recording"]]
        if (
            row["verification"]["status"] != "complete"
            or row["population"] != target["population"]
            or row["verification"]["input_sha256"] != target["recording"]["sha256"]
            or row["verification"]["frames"] != target["count"]
            or row["score_methods_checked"] != sorted(target["scores"])
        ):
            raise ValueError("input receipt recording identity differs")
        if (
            row["population"] == "target"
            and not row["verification"]["publisher_rows_checked"]
        ):
            raise ValueError("complete target publisher row verification required")
        if row["feature_parity"].get("graph_mamba", {}).get("status") != "passed":
            raise ValueError("CPU feature parity receipt required")
    for receipt, methods, device in (
        (tree, ("histogram",), "cpu"),
        (neural, ("graph_mamba", "gru"), "cuda"),
    ):
        if receipt["methods"] != list(methods) or receipt["device"] != device:
            raise ValueError("replay platform/method declaration differs")
        actual = receipt["records"]
        expected = {
            (method, r["recording"]["key"])
            for r in plan["records"]
            for method in methods
            if method in r["scores"]
        }
        if (
            len(actual) != len(expected)
            or {(r["method"], r["recording"]) for r in actual} != expected
        ):
            raise ValueError(
                "complete declared method/recording replay coverage required"
            )
        for row in actual:
            declared = planned[row["recording"]]
            frames = min(
                declared["scores"][row["method"]]["count"],
                plan["sampling"]["replay_chunks"] * plan["chunk_events"],
            )
            if (
                row["frames"] != frames
                or row["changed_scores"]
                or row["changed_decisions"]
                or row["maximum_absolute_difference"] != 0
            ):
                raise ValueError("exact bounded prefix replay required")
            if (
                row["method"] == "graph_mamba"
                and row["feature_parity"].get("status") != "passed"
            ):
                raise ValueError("CUDA feature parity receipt required")
    populations = {}
    for name in ("source", "target"):
        selected = [r for r in rows if r["population"] == name]
        populations[name] = dict(
            recordings=len(selected),
            frames=sum(r["verification"]["frames"] for r in selected),
        )
    result = dict(
        status="passed",
        plan=link(plan_path),
        implementation=link(__file__),
        inputs=link(inputs),
        cpu_replay=link(cpu_replay),
        cuda_replay=link(cuda_replay),
        populations=populations,
        replayed_prefix_frames=sum(
            r["frames"] for receipt in (tree, neural) for r in receipt["records"]
        ),
        conclusion="Declared input checks and bounded saved-score replays passed. This does not isolate the cause of poor transfer, validate all-frame inference replay, or establish independent acquisition support.",
    )
    atomic_write_json(output, result, allow_nan=False)
    return result
