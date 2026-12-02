"""Evaluate fixed ID novelty alongside saved source-selected classifier scores.

Run inside CPU Slurm: python -m scripts.event_novelty_report --suite SUITE
    --output NEW_DIRECTORY
No model execution, target access, calibration or profile updates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from graphids._fs import atomic_write_json, file_hash
from graphids.data.context import fit_normal_id_profiles, id_novelty
from graphids.metrics import frame_metrics
from scripts.event_failure_report import BUDGETS
from scripts.event_repeat_report import read_predictions, source_caches, summarize
from scripts.event_report import write_report
from scripts.event_suite_report import suite_report


def classifier_threshold(scores, allowance):
    """Conservative >= threshold for an integer FP allowance; None means never."""
    scores = np.asarray(scores)
    if not len(scores):
        return None
    if allowance >= len(scores):
        return float(scores.min())
    index = len(scores) - allowance - 1
    return float(np.nextafter(np.partition(scores, index)[index], np.inf))


def fit_budget_points(classifier, novel, labels, normal, *, rates=BUDGETS):
    """Reserve novelty FP first; thresholds use verified-normal selection only."""
    normal = normal & (labels == 0)
    count = int(normal.sum())
    if not count:
        raise ValueError("verified-normal validation exposure required")
    points = []
    novelty_fp = int((novel & normal).sum())
    for rate in rates:
        if not 0 <= rate < 1:
            raise ValueError("invalid empirical FPR budget")
        allowed = math.floor(rate * count)
        feasible = novelty_fp <= allowed
        points.append(
            dict(
                requested_fpr=rate,
                normal_frames=count,
                allowed_fp=allowed,
                novelty_fp=novelty_fp,
                classifier_threshold=classifier_threshold(classifier[normal], allowed),
                combined_feasible=feasible,
                combined_classifier_threshold=(
                    classifier_threshold(
                        classifier[normal & ~novel], allowed - novelty_fp
                    )
                    if feasible
                    else None
                ),
            )
        )
    return points


def decision_counts(predicted, labels, supported):
    positive, negative = labels == 1, labels == 0
    tp, fp = int((predicted & positive).sum()), int((predicted & negative).sum())
    return dict(
        tp=tp,
        fp=fp,
        positives=int(positive.sum()),
        negatives=int(negative.sum()),
        unknown=int((labels < 0).sum()),
        physical_rows=len(labels),
        supported_frames=int(supported.sum()),
        unsupported_positives=int((positive & ~supported).sum()),
        recall=tp / int(positive.sum()) if positive.any() else None,
        fpr=fp / int(negative.sum()) if negative.any() else None,
    )


def group_report(classifier, novel, supported, labels, points):
    all_rows = np.ones(len(labels), dtype=bool)
    budgets = []
    for point in points:
        threshold = point["classifier_threshold"]
        base = (
            classifier >= threshold
            if threshold is not None
            else np.zeros(len(labels), bool)
        )
        union = base | novel
        matched = None
        if point["combined_feasible"]:
            threshold = point["combined_classifier_threshold"]
            matched = novel | (
                classifier >= threshold if threshold is not None else False
            )
        budgets.append(
            dict(
                requested_fpr=point["requested_fpr"],
                classifier=decision_counts(base, labels, all_rows),
                unadjusted_or=decision_counts(union, labels, all_rows),
                combined_at_budget=decision_counts(matched, labels, all_rows)
                if matched is not None
                else None,
                incremental_tp=int((novel & ~base & (labels == 1)).sum()),
                incremental_fp=int((novel & ~base & (labels == 0)).sum()),
                overlap_tp=int((novel & base & (labels == 1)).sum()),
            )
        )
    return dict(
        classifier=frame_metrics(classifier, labels),
        novelty_supported_ranking=frame_metrics(
            novel[supported].astype(float), labels[supported]
        ),
        novelty=decision_counts(novel, labels, supported),
        budgets=budgets,
    )


def evaluate_scores(records, scores, profiles):
    if set(scores) != {
        k for k, r in records.items() if r["recording"].role == "val_query"
    }:
        raise ValueError("prediction/validation recording coverage differs")
    keys = list(scores)
    sizes = [len(scores[k]) for k in keys]
    labels = np.concatenate([scores[k][:, 0] for k in keys])
    classifier = np.concatenate([scores[k][:, 1] for k in keys])
    novelty = [
        id_novelty(
            records[k]["arrays"]["ids"], records[k]["recording"].vehicle, profiles
        )
        for k in keys
    ]
    novel = np.concatenate([v[0] for v in novelty])
    supported = np.concatenate([v[1] for v in novelty])
    normal = np.concatenate(
        [
            np.full(n, records[k]["recording"].verified_normal, bool)
            for k, n in zip(keys, sizes, strict=True)
        ]
    )
    points = fit_budget_points(classifier, novel, labels, normal)

    def report(mask):
        return group_report(
            classifier[mask], novel[mask], supported[mask], labels[mask], points
        )

    bounds = np.r_[0, np.cumsum(sizes)]
    by_recording = {
        k: report(slice(int(bounds[i]), int(bounds[i + 1]))) for i, k in enumerate(keys)
    }
    families = sorted({records[k]["family"] for k in keys})
    by_family = {
        family: report(
            np.concatenate(
                [
                    np.full(n, records[k]["family"] == family, bool)
                    for k, n in zip(keys, sizes, strict=True)
                ]
            )
        )
        for family in families
    }
    return dict(
        physical_rows=len(labels),
        budget_points=points,
        aggregate=report(slice(None)),
        normal_exposure=report(normal),
        non_dos=report(
            np.concatenate(
                [
                    np.full(n, records[k]["family"] != "dos", bool)
                    for k, n in zip(keys, sizes, strict=True)
                ]
            )
        ),
        by_family=by_family,
        by_recording=by_recording,
    )


def novelty_report(suite_root, output):
    from scripts.event_quality_suite import verify
    from scripts.event_repeat_report import checkpoint_manifest

    verify(suite_root)
    result = suite_report(suite_root / "suite.json", phase="candidate")
    if result["status"] != "complete" or len(result["arms"]) != 1:
        raise ValueError("novelty report needs one complete candidate suite")
    run = result["arms"][0]
    if not run["classification_trained"]:
        raise ValueError("trained classifier required")
    config = yaml.safe_load(Path(run["config"]).read_text())
    records = source_caches(config)
    profiles = fit_normal_id_profiles(
        SimpleNamespace(recording=r["recording"], arrays=r["arrays"])
        for r in records.values()
    )
    directory = Path(run["best"]["index"]).parent
    scores = read_predictions(directory, records)
    reproduced = summarize(
        np.concatenate(list(scores.values())), heads=("classification",)
    )["classification"]
    for name, value in reproduced.items():
        if run["best"]["metrics"].get(f"classification_{name}") != value:
            raise ValueError(f"saved classifier metrics do not reproduce: {name}")
    report = dict(
        status="complete",
        created_at=datetime.now(UTC).isoformat(),
        suite=str(suite_root),
        selected_epoch=run["best"]["epoch"] + 1,
        selection="Existing earliest aggregate classifier-AP winner; unchanged.",
        interpretation="Reused source-selection diagnostics. No independent confirmation, zero-shot transfer, production calibration or detector promotion.",
        profiles=profiles,
        **evaluate_scores(records, scores, profiles),
    )
    index = json.loads((directory / "index.json").read_text())
    inputs = [
        suite_root / "suite.json",
        Path(run["config"]),
        Path(config["config"]["data"]["manifest_path"]),
        directory / "index.json",
    ]
    if "storage" in index:
        inputs.append(directory / index["storage"]["file"])
    else:
        inputs.extend(
            directory / f"{number:08d}.npz" for number in range(len(index["chunks"]))
        )
    profile_path = output / "profiles.json"
    atomic_write_json(profile_path, profiles, allow_nan=False)
    text = markdown(report)
    write_report(output, report, checkpoint_manifest(config), inputs, text)
    artifacts = {p.name: file_hash(p) for p in output.iterdir() if p.is_file()}
    atomic_write_json(output / "artifact-sha256.json", artifacts, allow_nan=False)
    return report


def markdown(report):
    lines = [
        "# ID-novelty and classifier decisions",
        "",
        report["interpretation"],
        "",
        f"Selected epoch: {report['selected_epoch']}. Physical rows: {report['physical_rows']:,}.",
        "",
        "| Recording | Novelty TP | Novelty FP | Positives |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, value in report["by_recording"].items():
        row = value["novelty"]
        lines.append(f"| {key} | {row['tp']} | {row['fp']} | {row['positives']} |")
    lines += [
        "",
        "Thresholds use verified-normal selection captures. Novelty is a fixed OR rule; infeasible budgets are explicit. Full classifier/union/matched-budget counts, support, families and input hashes are in report.json.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run the saved-score study inside a CPU Slurm allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    novelty_report(args.suite.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
