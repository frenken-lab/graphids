"""Verify completed source scores and summarize declared training seeds."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from graphids._fs import atomic_write_json
from graphids.artifacts import link, verify_link
from graphids.comparison import population_metrics
from graphids.detection import classifier_threshold
from graphids.exp.comparison import load_study, source_events


def summarize_replays(root, receipts, output):
    """Close exact replay coverage across original CPU/GPU execution platforms.

    Each worker must reconstruct its training-only timing profile exactly and
    reproduce every saved float32 score. Combining receipts never changes that
    requirement or rewrites an original failed receipt.
    """
    if output.exists():
        raise FileExistsError(output)
    cfg, _, _ = load_study(root, verify_data=True)
    study = link(root / "study.json")
    expected = {(method, seed) for method in cfg.methods for seed in cfg.seeds}
    runs = {}
    plan = implementation = None
    for path in receipts:
        receipt = json.loads(path.read_text())
        if (
            receipt["status"] not in ("passed", "partial_passed")
            or receipt["study"] != study
            or receipt["declared_methods"] != cfg.methods
            or receipt["target_predictions"] != 0
        ):
            raise ValueError("successful matching source replay receipt required")
        for name in ("plan", "implementation"):
            verify_link(receipt[name])
        if plan is None:
            plan, implementation = receipt["plan"], receipt["implementation"]
        elif (plan, implementation) != (receipt["plan"], receipt["implementation"]):
            raise ValueError("replay plan or implementation differs between workers")
        methods = receipt["checked_methods"]
        if len(methods) != len(set(methods)) or set(methods) - set(cfg.methods):
            raise ValueError("replay worker method scope differs")
        worker_runs = set()
        for entry in receipt["runs"]:
            run = json.loads(verify_link(entry).read_text())
            key = run["method"], run["seed"]
            if key not in expected or key in runs or run["method"] not in methods:
                raise ValueError("duplicate or undeclared selected-checkpoint replay")
            report_path = root / f"{key[0]}-seed{key[1]}" / "report.json"
            report = json.loads(report_path.read_text())
            if (
                run["status"] != "passed"
                or run["source_report"] != link(report_path)
                or run["model"] != report["model"]
                or report["status"] != "complete"
                or report["study"] != study
                or (report["method"], report["seed"]) != key
            ):
                raise ValueError("replayed checkpoint/source report identity differs")
            verify_link(run["model"])
            coverage = json.loads(verify_link(report["score_index"]).read_text())[
                "records"
            ]
            records = run["records"]
            if len(records) != len(coverage) or len(
                {r["recording"] for r in records}
            ) != len(records):
                raise ValueError("exact replay physical-row coverage required")
            by_name = {r["recording"]: r for r in records}
            for row in coverage:
                replay = by_name.get(row["recording"])
                if (
                    replay is None
                    or replay["frames"] != row["count"]
                    or replay["score_artifact"] != row["artifact"]
                    or replay["differing_score_values"] != 0
                    or replay["differing_source_threshold_decisions"] != 0
                    or replay["maximum_absolute_error"] != 0
                ):
                    raise ValueError("exact replay score/decision coverage differs")
                values = np.load(
                    verify_link(row["artifact"]), mmap_mode="r", allow_pickle=False
                )
                if (
                    values.dtype != np.float32
                    or values.shape != (row["count"],)
                    or hashlib.sha256(values).hexdigest()
                    != replay["replay_value_sha256"]
                ):
                    raise ValueError("replayed values differ from saved float32 scores")
            runs[key] = entry
            worker_runs.add(key)
        if worker_runs != {(method, seed) for method in methods for seed in cfg.seeds}:
            raise ValueError("replay worker has incomplete declared seed coverage")
    if set(runs) != expected:
        raise ValueError("complete declared method/seed replay coverage required")
    result = dict(
        status="passed",
        study=study,
        plan=plan,
        implementation=implementation,
        aggregation_implementation=link(__file__),
        receipts=[link(path) for path in receipts],
        runs=[runs[key] for key in sorted(runs)],
        target_predictions=0,
        acceptance="Exact training-only timing reconstruction on each worker; exact float32 scores and source-threshold decisions for all declared checkpoints and selection rows.",
    )
    atomic_write_json(output, result)
    return result


def check_metrics(saved, actual, path="metrics"):
    """Check every published field; allow newly introduced reporting fields."""
    if isinstance(saved, dict):
        if not isinstance(actual, dict) or saved.keys() - actual.keys():
            raise ValueError(f"source metric fields differ: {path}")
        for key, value in saved.items():
            check_metrics(value, actual[key], f"{path}.{key}")
    elif isinstance(saved, float):
        if not isinstance(actual, (float, int)) or not math.isclose(
            saved, actual, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"source metric differs: {path}")
    elif saved != actual:
        raise ValueError(f"source metric differs: {path}")


def source_endpoints(report):
    metrics = report["metrics"]
    return dict(
        aggregate_ap=metrics["aggregate"]["frame_ap"],
        non_dos_ap=metrics["non_dos"]["frame_ap"],
        family_macro_ap=metrics["family_macro_ap"],
        recording_macro_ap=metrics["recording_macro_ap"],
        non_dos_tp=metrics["non_dos_operating_point"]["tp"],
        non_dos_recall=metrics["non_dos_operating_point"]["recall"],
        all_negative_fp=metrics["aggregate_operating_point"]["fp"],
        verified_normal_fp=metrics["verified_normal_operating_point"]["fp"],
        dos_tp=metrics["by_family"]
        .get("dos", {})
        .get("operating_point", {})
        .get("tp", 0),
    )


def seed_statistics(rows):
    """Descriptive variability across fitted seeds, without confidence claims."""
    return {
        key: dict(
            mean=float(np.mean(values)),
            sample_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            minimum=float(np.min(values)),
            maximum=float(np.max(values)),
        )
        for key in rows[0]
        if (values := [row[key] for row in rows])
    }


def verify_source_run(root, method, seed, cfg, source, protocol, selection):
    path = root / f"{method}-seed{seed}" / "report.json"
    report = json.loads(path.read_text())
    if (
        report["status"] != "complete"
        or report["phase"] != "source_development"
        or report["method"] != method
        or report["seed"] != seed
        or report["study"] != link(root / "study.json")
        or report["source_manifest_digest"] != source.digest
    ):
        raise ValueError(
            "completed run identity differs from declared study/method/seed"
        )
    for name in ("model", "timing", "history", "score_index"):
        verify_link(report[name])
    history = json.loads(verify_link(report["history"]).read_text())
    epochs = 1 if method == "histogram" else cfg.epochs
    if len(history) != epochs or [row["epoch"] for row in history] != list(
        range(epochs)
    ):
        raise ValueError("complete declared epoch history required")
    best = max(
        range(epochs), key=lambda i: history[i]["metrics"]["aggregate"]["frame_ap"]
    )
    known = sum(
        row["positives"] + row["negatives"]
        for row in protocol["population"]
        if row["role"] == "train_query"
    )
    if (
        report["best_epoch"] != best
        or report["training_known_frames_per_epoch"] != known
        or any(row["training_known_frames"] != known for row in history)
    ):
        raise ValueError(
            "selected epoch or training exposure differs from declared rule"
        )
    index = json.loads(verify_link(report["score_index"]).read_text())
    coverage = index["records"]
    if (
        index["prediction_unit"] != "observed_frame"
        or len(coverage) != len(selection)
        or {row["recording"] for row in coverage} != set(selection)
    ):
        raise ValueError("exact source-selection physical-row coverage required")
    scores = {}
    for row in coverage:
        event = selection[row["recording"]]
        if (
            row["digest"] != event.digest
            or row["count"] != event.count
            or row["row_start"] != 0
        ):
            raise ValueError("source-selection row identity differs")
        value = np.load(verify_link(row["artifact"]), mmap_mode="r", allow_pickle=False)
        if (
            value.dtype != np.float32
            or value.shape != (event.count,)
            or not np.isfinite(value).all()
        ):
            raise ValueError("finite float32 source-selection score vector required")
        scores[row["recording"]] = value
    normal = np.concatenate(
        [scores[k] for k, event in selection.items() if event.recording.verified_normal]
    )
    allowance = math.floor(cfg.normal_fpr * len(normal))
    threshold = classifier_threshold(normal, allowance)
    if (
        report["source_threshold"] != threshold
        or np.count_nonzero(normal >= threshold) > allowance
    ):
        raise ValueError(
            "source threshold differs from declared verified-normal budget"
        )
    families = {row["recording"]: row["family"] for row in protocol["population"]}
    measured = population_metrics(
        selection,
        scores,
        families,
        thresholds={event.recording.vehicle: threshold for event in selection.values()},
        corpus_by_dataset=cfg.corpus_by_dataset,
    )
    check_metrics(report["metrics"], measured)
    if not math.isclose(
        history[best]["metrics"]["aggregate"]["frame_ap"],
        measured["aggregate"]["frame_ap"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("selected scores do not match selected history AP")
    return dict(
        method=method,
        seed=seed,
        report=link(path),
        selected_epoch_zero_based=best,
        source_threshold=threshold,
        endpoints=source_endpoints(report),
        family_counts={
            name: row["operating_point"] for name, row in measured["by_family"].items()
        },
        runtime_seconds=report["runtime_seconds"],
        neural_parameters=report["neural_parameters"],
        verification="Study/data/model/history/score hashes, row coverage, epoch rule, normal budget and all saved metrics verified. Checkpoint inference replay is a separate check.",
    )


def summarize_source(root, output):
    """Read completed runs only; never summarize an unfinished seed set."""
    if output.exists():
        raise FileExistsError(output)
    cfg, source, protocol = load_study(root, verify_data=True)
    events = source_events(protocol)
    selection = {
        k: event for k, event in events.items() if event.recording.role == "val_query"
    }
    runs, missing = [], []
    for method in cfg.methods:
        for seed in cfg.seeds:
            if not (root / f"{method}-seed{seed}" / "report.json").exists():
                missing.append(dict(method=method, seed=seed))
                continue
            verified = verify_source_run(
                root, method, seed, cfg, source, protocol, selection
            )
            runs.append(verified)
            print(f"Verified {method} seed {seed}", flush=True)
    complete = {
        method: [r for r in runs if r["method"] == method]
        for method in cfg.methods
        if not any(r["method"] == method for r in missing)
    }
    summaries = {
        method: dict(
            seeds=cfg.seeds, endpoints=seed_statistics([r["endpoints"] for r in rows])
        )
        for method, rows in complete.items()
    }
    paired = {}
    if "graph_mamba" in complete:
        for control in cfg.methods:
            if control == "graph_mamba" or control not in complete:
                continue
            differences = []
            family_changes = []
            for seed in cfg.seeds:
                graph = next(r for r in complete["graph_mamba"] if r["seed"] == seed)
                other = next(r for r in complete[control] if r["seed"] == seed)
                differences.append(
                    {
                        key: graph["endpoints"][key] - value
                        for key, value in other["endpoints"].items()
                    }
                )
                family_changes.append(
                    dict(
                        seed=seed,
                        tp_difference={
                            family: row["tp"] - other["family_counts"][family]["tp"]
                            for family, row in graph["family_counts"].items()
                            if row["positives"]
                        },
                    )
                )
            paired[control] = dict(
                seeds=cfg.seeds,
                per_seed=differences,
                descriptive=seed_statistics(differences),
                per_seed_family_tp_changes=family_changes,
                interpretation="GraphIDS minus control. Seed variability is descriptive, not acquisition uncertainty or independent confirmation.",
            )
    result = dict(
        status="complete" if not missing else "incomplete",
        phase="source_development",
        study=link(root / "study.json"),
        source_manifest_digest=source.digest,
        declared_seeds=cfg.seeds,
        training_corpora=sorted(
            {
                cfg.corpus_by_dataset[r.dataset]
                for r in source.records
                if r.role == "train_query"
            }
        ),
        selection_corpora=sorted(
            {
                cfg.corpus_by_dataset[r.dataset]
                for r in source.records
                if r.role == "val_query"
            }
        ),
        runs=runs,
        missing=missing,
        complete_method_summaries=summaries,
        paired_graph_differences=paired,
        interpretation="All declared methods/seeds retained; no seed, checkpoint or threshold selected from this summary. Reused source selection; no statistical superiority, HCRL selection or independent assessment claim.",
    )
    atomic_write_json(output, result)
    return result
