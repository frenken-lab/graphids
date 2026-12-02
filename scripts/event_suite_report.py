"""Summarize a submitted event suite without loading weights or retuning thresholds.

python scripts/event_suite_report.py /path/to/suite.json
Only complete, comparable fits produce a complete comparison. Partial learning
curves remain visible, and the reported 0.5 operating point is diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import yaml

from graphids.evaluation import score_heads


def summarize_run(config, run_dir):
    model = config["config"]["model"]
    classification_trained = model.get("classification_weight", 1.0) > 0
    payload_trained = model.get("payload_weight", 1.0) > 0
    selection_head = "classification" if classification_trained else "payload"
    selection_metric = f"{selection_head}_frame_ap"
    manifest = run_dir / ".graphids/manifest.json"
    status = (
        json.loads(manifest.read_text())["status"] if manifest.exists() else "pending"
    )
    epochs, coverage, population = [], None, None
    for path in sorted((run_dir / "artifacts").glob("val-events-epoch*/index.json")):
        index = json.loads(path.read_text())
        expected_heads = (
            ("classification",)
            if model.get("execution_mode", "full") == "classifier_only"
            else ("classification", "payload")
        )
        if score_heads(index) != expected_heads:
            raise ValueError(f"score availability differs from execution mode: {path}")
        if index.get("prediction_unit") != "observed_frame":
            raise ValueError(f"unexpected prediction unit: {path}")
        if not index.get("coverage") or set(index.get("by_recording", {})) != set(
            index["coverage"]
        ):
            raise ValueError(f"missing recording coverage or metrics: {path}")
        current = index["coverage"]
        metrics = index["metrics"]
        counts = {
            k: metrics[k]
            for k in (
                "classification_frames",
                "classification_positives",
                "classification_negatives",
            )
        }
        if coverage is not None and (current != coverage or counts != population):
            raise ValueError(f"evaluation cohort changed between epochs: {path}")
        coverage, population = current, counts
        ap = metrics.get(selection_metric)
        if ap is None or not math.isfinite(ap):
            raise ValueError(f"missing finite {selection_head} AP: {path}")
        recording_ap = {}
        for name, group in index["by_recording"].items():
            if (
                group[f"{selection_head}_positives"]
                and group[f"{selection_head}_negatives"]
            ):
                value = group.get(selection_metric)
                if value is None or not math.isfinite(value):
                    raise ValueError(f"missing finite recording AP: {name}: {path}")
                recording_ap[name] = value
        epochs.append(
            dict(
                epoch=int(path.parent.name.removeprefix("val-events-epoch")),
                index=str(path),
                metrics=metrics,
                by_recording=index["by_recording"],
                recording_macro_ap=(
                    math.fsum(recording_ap.values()) / len(recording_ap)
                    if recording_ap
                    else None
                ),
                recordings_by_ap=sorted(
                    recording_ap, key=lambda name: (recording_ap[name], name)
                ),
            )
        )
    expected = config["config"]["trainer"]["max_epochs"]
    complete = status == "finished" and [e["epoch"] for e in epochs] == list(
        range(expected)
    )
    # Iteration order makes tied AP select the first epoch, as top-k checkpointing does.
    best = max(epochs, key=lambda e: e["metrics"][selection_metric]) if epochs else None
    return dict(
        status="complete" if complete else "incomplete",
        run_status=status,
        run_dir=str(run_dir),
        expected_epochs=expected,
        completed_epochs=len(epochs),
        coverage=coverage,
        label_population=population,
        classification_trained=classification_trained,
        payload_trained=payload_trained,
        payload_available=model.get("execution_mode", "full") == "full",
        selection_metric=selection_metric,
        best=best,
        final=epochs[-1] if epochs else None,
        learning_curve=[dict(epoch=e["epoch"], metrics=e["metrics"]) for e in epochs],
    )


def suite_report(path, *, phase=None):
    suite = json.loads(path.read_text())
    root = Path(suite["root"])
    arms, errors = [], []
    cohort = None
    for job in suite["training_jobs"]:
        if phase is not None and phase not in job.get("phases", []):
            continue
        cfg = yaml.safe_load(Path(job["config"]).read_text())
        name = cfg["experiment_name"]
        run_dir = root / "runs" / cfg["dataset"] / name / name
        arm = dict(name=name, job_id=job.get("job_id"), config=job["config"])
        try:
            arm.update(summarize_run(cfg, run_dir))
            if arm["coverage"] is not None:
                current = (arm["coverage"], arm["label_population"])
                if cohort is not None and current != cohort:
                    raise ValueError(
                        "evaluation coverage or label population differs across arms"
                    )
                cohort = current
        except (KeyError, ValueError) as exc:
            arm.update(status="invalid", error=str(exc))
            errors.append(f"{name}: {exc}")
        arms.append(arm)
    complete = bool(arms) and all(a["status"] == "complete" for a in arms)
    return dict(
        schema_version=1,
        status="complete" if complete else "incomplete",
        selection=(
            "maximum aggregate validation classification AP; earliest epoch on ties"
            if all(a.get("classification_trained", True) for a in arms)
            else "maximum per-arm selection_metric; earliest epoch on ties"
        ),
        interpretation="Exploratory source validation. No independent test or alert-budget assessment.",
        threshold="0.5 diagnostic only; no threshold fitted by this report",
        payload="Full-mode classification-only arms have untrained payload scores; classifier-core arms have no payload predictions. Exclude both from detector comparisons.",
        classification="Payload-only arm has untrained classification scores; exclude them from detector comparisons.",
        errors=errors,
        arms=arms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("candidate", "controls", "context"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = suite_report(args.suite, phase=args.phase)
    output = args.output or args.suite.parent / "comparison-results.json"
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(f"{report['status']}: {output}")
    for arm in report["arms"]:
        best = arm.get("best")
        metric = arm.get("selection_metric", "classification_frame_ap")
        detail = (
            f"best {metric}={best['metrics'][metric]:.6f}, "
            f"recording macro AP={best['recording_macro_ap']}, epoch={best['epoch'] + 1}"
            if best
            else "no complete validation epoch"
        )
        print(f"{arm['job_id']} {arm['status']}: {detail}")
        if best:
            for name in best["recordings_by_ap"][:3]:
                group = best["by_recording"][name]
                payload = "untrained" if arm["payload_available"] else "unavailable"
                if arm["payload_trained"]:
                    ap = group.get("payload_frame_ap")
                    payload = "undefined" if ap is None else f"{ap:.6f}"
                    payload += f" ({group['payload_frames']}/{group['classification_frames']} known rows)"
                print(
                    f"  {name}: classification AP="
                    + (
                        f"{group['classification_frame_ap']:.6f}"
                        if arm["classification_trained"]
                        else "untrained"
                    )
                    + f", payload AP={payload}"
                )
    if args.require_complete and report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
