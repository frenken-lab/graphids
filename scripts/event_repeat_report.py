"""Compare fresh pooled seeds on frozen source selection data, without fitting.

Read complete saved predictions at each seed's aggregate-AP-selected epoch.
Families come from reviewed manifest annotations. Non-DoS excludes whole DoS
captures and retains normal captures. Threshold budgets are selection diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from graphids._fs import file_hash
from graphids.data.recordings import CANRecordingManifest
from graphids.evaluation import iter_score_chunks, score_heads
from graphids.metrics import frame_metrics
from scripts.event_failure_report import BUDGETS, budget_point, decisions, quantiles
from scripts.event_suite_report import suite_report


def comparable_config(config):
    config = json.loads(json.dumps(config))
    for key in ("seed", "experiment_name", "git_sha"):
        config.pop(key, None)
    config["config"]["data"].pop("manifest_path", None)
    return config


def checkpoint_manifest(config):
    """Match the datamodule's source-only checkpoint identity, including references."""
    data = config["config"]["data"]
    raw = CANRecordingManifest.load(data["manifest_path"], verify_files=False)
    return CANRecordingManifest(
        tuple(
            r
            for r in raw.records
            if r.role.startswith(("train_", "val_")) and r.dataset in data["datasets"]
        ),
        provenance_reviewed=True,
    )


def source_caches(config):
    data = config["config"]["data"]
    manifest_path = Path(data["manifest_path"])
    manifest = CANRecordingManifest.load(manifest_path, verify_files=False)
    families = json.loads(manifest_path.read_text())["attack_families"]
    result = {}
    for rec in manifest.records:
        if rec.dataset not in data["datasets"] or rec.role not in (
            "train_query",
            "val_query",
        ):
            continue
        if file_hash(Path(rec.path)) != rec.sha256:
            raise ValueError(f"source recording changed: {rec.key}")
        digest = hashlib.sha256(
            json.dumps(asdict(rec), sort_keys=True).encode()
        ).hexdigest()
        root = Path(data["cache_root"]) / f"event-v1-{digest}"
        metadata = json.loads((root / "metadata.json").read_text())
        # JSON represents interval tuples as lists.
        if metadata["digest"] != digest or metadata["recording"] != json.loads(
            json.dumps(asdict(rec))
        ):
            raise ValueError("source cache metadata differs")
        arrays = {
            name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("times", "ids", "labels", "lengths")
        }
        if any(len(a) != metadata["count"] for a in arrays.values()):
            raise ValueError("source cache is incomplete")
        times, labels = arrays["times"], arrays["labels"]
        if (
            not np.isfinite(times).all()
            or (np.diff(times) < 0).any()
            or not np.isin(labels, [-1, 0, 1]).all()
            or (rec.verified_normal and (labels != 0).any())
        ):
            raise ValueError("invalid source clocks/labels")
        result[rec.key] = dict(
            recording=rec, digest=digest, family=families[rec.key], arrays=arrays
        )
    return result


def read_predictions(directory, records):
    heads = score_heads(json.loads((directory / "index.json").read_text()))
    validation = {
        k: r for k, r in records.items() if r["recording"].role == "val_query"
    }
    scores = {
        k: np.empty((len(r["arrays"]["labels"]), 4)) for k, r in validation.items()
    }
    coverage = {}
    for chunk, values in iter_score_chunks(directory):
        key, lo, count = chunk["recording"], chunk["row_start"], chunk["count"]
        if key not in validation or lo != coverage.get(key, 0):
            raise ValueError("missing/duplicate/unexpected source prediction rows")
        rec, hi = validation[key], lo + count
        arrays = rec["arrays"]
        if hi > len(arrays["labels"]) or chunk["source_digest"] != rec["digest"]:
            raise ValueError("prediction source/count differs")
        expected = np.column_stack(
            [arrays[name][lo:hi] for name in ("times", "ids", "labels")]
        )
        support = (arrays["lengths"][lo:hi] > 0) & rec[
            "recording"
        ].payload_length_verified
        if "payload" not in heads:
            support = np.zeros(count, dtype=bool)
        if not np.array_equal(values[:, :3], expected) or not np.array_equal(
            values[:, 5], support
        ):
            raise ValueError(
                "prediction rows differ from source timestamps/IDs/labels/support"
            )
        valid_scores = (
            np.isfinite(values).all()
            if "payload" in heads
            else (np.isfinite(values[:, :4]).all() and np.isnan(values[:, 4]).all())
        )
        if not valid_scores or ((values[:, 3] < 0) | (values[:, 3] > 1)).any():
            raise ValueError("invalid prediction scores")
        scores[key][lo:hi] = values[:, 2:]
        coverage[key] = hi
    if coverage != {k: len(v) for k, v in scores.items()}:
        raise ValueError("incomplete source prediction coverage")
    return scores


def summarize(values, *, heads=("classification", "payload")):
    labels, classifier, payload, support = values.T
    support = support.astype(bool)
    result = dict(
        physical_rows=len(values),
        unknown=int((labels < 0).sum()),
        classification=frame_metrics(classifier, labels, threshold=0.5),
    )
    if "payload" in heads:
        result.update(
            payload=frame_metrics(payload[support], labels[support]),
            classification_on_payload_support=frame_metrics(
                classifier[support], labels[support]
            ),
            unsupported_payload_positives=int(((labels == 1) & ~support).sum()),
        )
    return result


def check_saved_metrics(summary, expected):
    for head in ("classification", "payload"):
        if head not in summary:
            continue
        for metric, value in summary[head].items():
            key = f"{head}_{metric}"
            if key not in expected or value != expected[key]:
                raise ValueError(f"saved metrics do not reproduce: {key}")


def grouped_report(scores, families, normals, *, heads=("classification", "payload")):
    if set(families) != set(scores) or not set(normals) <= set(scores) or not normals:
        raise ValueError("explicit reviewed families and normal exposure required")
    normal_values = np.concatenate([scores[k] for k in normals])
    normal_values = normal_values[normal_values[:, 0] == 0]
    points = {}
    for name, column in (("classification", 1), ("payload", 2)):
        if name not in heads:
            continue
        support = (
            normal_values[:, 3].astype(bool)
            if name == "payload"
            else np.ones(len(normal_values), bool)
        )
        points[name] = [
            budget_point(normal_values[:, column], support, rate) for rate in BUDGETS
        ]
    by_recording = {}
    for key, values in scores.items():
        labels, classifier, payload, support = values.T
        support = support.astype(bool)
        entry = summarize(values, heads=heads)
        entry["score_quantiles"] = {
            name: dict(
                classification=quantiles(classifier[mask]),
                **(
                    {"payload": quantiles(payload[mask & support])}
                    if "payload" in heads
                    else {}
                ),
            )
            for name, mask in (
                ("positive", labels == 1),
                ("negative", labels == 0),
                ("unknown", labels < 0),
            )
        }
        entry["at_normal_budgets"] = {
            name: [
                decisions(
                    values[:, column],
                    support if name == "payload" else np.ones(len(values), bool),
                    labels,
                    point,
                )
                for point in points[name]
            ]
            for name, column in (("classification", 1), ("payload", 2))
            if name in heads
        }
        entry["head_disagreement"] = []
        for j, rate in enumerate(BUDGETS if "payload" in heads else ()):
            c = classifier >= points["classification"][j]["threshold"]
            p = support & (payload >= points["payload"][j]["threshold"])
            entry["head_disagreement"].append(
                dict(
                    requested_fpr=rate,
                    **{
                        name: dict(
                            both=int((mask & c & p).sum()),
                            classifier_only=int((mask & c & ~p).sum()),
                            payload_only=int((mask & ~c & p).sum()),
                            neither=int((mask & ~c & ~p).sum()),
                        )
                        for name, mask in (
                            ("positive", labels == 1),
                            ("negative", labels == 0),
                            ("unknown", labels < 0),
                        )
                    },
                )
            )
        by_recording[key] = entry
    by_family = {
        family: dict(
            recordings=[k for k in scores if families[k] == family],
            **summarize(
                np.concatenate([v for k, v in scores.items() if families[k] == family]),
                heads=heads,
            ),
        )
        for family in sorted(set(families.values()))
    }
    non_dos = [k for k in scores if families[k] != "dos"]
    ap = [
        v["classification"]["frame_ap"]
        for v in by_recording.values()
        if "frame_ap" in v["classification"]
    ]
    family_ap = [
        v["classification"]["frame_ap"]
        for v in by_family.values()
        if "frame_ap" in v["classification"]
    ]
    return dict(
        aggregate=summarize(np.concatenate(list(scores.values())), heads=heads),
        by_recording=by_recording,
        by_family=by_family,
        non_dos=dict(
            recordings=non_dos,
            **summarize(np.concatenate([scores[k] for k in non_dos]), heads=heads),
        )
        if non_dos
        else None,
        recording_macro_ap=math.fsum(ap) / len(ap) if ap else None,
        family_macro_ap=math.fsum(family_ap) / len(family_ap) if family_ap else None,
        normal_budget_points=points,
    )


def checkpoint_audit(run, seed, manifest_digest):
    import torch

    result, selected_ids = [], None
    for path in sorted((Path(run["run_dir"]) / "checkpoints").glob("*.ckpt")):
        digest = file_hash(path)
        if path.with_suffix(path.suffix + ".sha256").read_text().strip() != digest:
            raise ValueError("checkpoint SHA sidecar differs")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        contract = saved["event_input_contract"]
        if (
            contract["schema_version"] != 2
            or contract["model_config"].get("timing_scope", "pooled") != "pooled"
        ):
            raise ValueError("repeat checkpoint is not pooled schema 2")
        if contract["source_manifest_digest"] != manifest_digest:
            raise ValueError("checkpoint source manifest differs")
        epoch = saved["epoch"]
        if path.name == "last.ckpt" and epoch != run["final"]["epoch"]:
            raise ValueError("last checkpoint epoch differs from final predictions")
        if epoch == run["best"]["epoch"]:
            selected_ids = saved["state_dict"]["timing_ids"].cpu().numpy().copy()
        result.append(
            dict(
                path=str(path),
                sha256=digest,
                epoch=epoch,
                global_step=saved["global_step"],
                seed=seed,
            )
        )
    if selected_ids is None or not any(
        Path(r["path"]).name == "last.ckpt" for r in result
    ):
        raise ValueError("missing selected/final checkpoint")
    return result, selected_ids


def repeat_report(suites):
    from scripts.event_quality_suite import verify

    runs, reference, seen_seeds = [], None, set()
    for root in suites:
        verify(root)
        suite = json.loads((root / "suite.json").read_text())
        seed = suite["seed"]
        if seed in seen_seeds:
            raise ValueError("duplicate repeat seed")
        seen_seeds.add(seed)
        report = suite_report(root / "suite.json", phase="candidate")
        if report["status"] != "complete" or len(report["arms"]) != 1:
            raise ValueError(f"repeat suite incomplete: {root}")
        run = report["arms"][0]
        if not run.get("classification_trained", True):
            raise ValueError(
                "repeat classifier diagnostics require a trained classifier"
            )
        config = yaml.safe_load(Path(run["config"]).read_text())
        if config["seed"] != seed or config["config"].get("ckpt_path"):
            raise ValueError("repeat seed/fresh-fit configuration differs")
        identity = (
            comparable_config(config),
            json.loads(Path(config["config"]["data"]["manifest_path"]).read_text()),
            json.loads((root / "training-cohort.json").read_text()),
        )
        if reference is not None and identity != reference:
            raise ValueError(
                "repeat configs/source populations differ beyond seed/identity"
            )
        reference = identity
        gate = json.loads((root / "candidate-gate/gate.json").read_text())
        if gate["status"] != "passed":
            raise ValueError("repeat CUDA gate did not pass")
        records = source_caches(config)
        validation = {
            k: r for k, r in records.items() if r["recording"].role == "val_query"
        }
        manifest = checkpoint_manifest(config)
        checkpoints, timing_ids = checkpoint_audit(run, seed, manifest.digest)
        prediction_hashes = {}
        for index in sorted(
            (Path(run["run_dir"]) / "artifacts").glob("val-events-epoch*/index.json")
        ):
            metadata = json.loads(index.read_text())
            storage = metadata["storage"]
            binary = index.parent / storage["file"]
            if metadata["coverage"] != run["coverage"]:
                raise ValueError("incomplete epoch prediction coverage")
            if storage.get("retained", True) is False:
                callbacks = config["config"].get("callbacks", {})
                retention_enabled = any(
                    spec
                    and spec.get("class_path")
                    == "graphids.callbacks.RetainSelectedEventScores"
                    for spec in callbacks.values()
                )
                if not retention_enabled or str(index) in (
                    run["best"]["index"],
                    run["final"]["index"],
                ):
                    raise ValueError(
                        "selected/final predictions missing or retention not configured"
                    )
                continue
            if (
                metadata["coverage"] != run["coverage"]
                or binary.stat().st_size != math.prod(storage["shape"]) * 8
            ):
                raise ValueError("incomplete epoch prediction storage/coverage")
            if str(index) in (run["best"]["index"], run["final"]["index"]):
                prediction_hashes[str(binary)] = file_hash(binary)
        directory = Path(run["best"]["index"]).parent
        scores = read_predictions(directory, records)
        heads = score_heads(json.loads((directory / "index.json").read_text()))
        detail = grouped_report(
            scores,
            {k: r["family"] for k, r in validation.items()},
            [k for k, r in validation.items() if r["recording"].verified_normal],
            heads=heads,
        )
        check_saved_metrics(detail["aggregate"], run["best"]["metrics"])
        for key, item in detail["by_recording"].items():
            check_saved_metrics(item, run["best"]["by_recording"][key])
            ids = records[key]["arrays"]["ids"]
            first = np.zeros(len(ids), dtype=bool)
            first[np.unique(ids, return_index=True)[1]] = True
            timing_support = ~first & np.isin(ids, timing_ids)
            labels = records[key]["arrays"]["labels"]
            item["support_strata"] = {
                name: dict(
                    rows=int(mask.sum()),
                    first_seen=int((mask & first).sum()),
                    timing_supported=int((mask & timing_support).sum()),
                )
                for name, mask in (
                    ("positive", labels == 1),
                    ("negative", labels == 0),
                    ("unknown", labels < 0),
                )
            }
        training = {}
        for rec in records.values():
            if rec["recording"].role != "train_query":
                continue
            entry = training.setdefault(
                rec["family"], dict(recordings=[], positives=0, negatives=0, unknown=0)
            )
            entry["recordings"].append(rec["recording"].key)
            labels = rec["arrays"]["labels"]
            for name, mask in (
                ("positives", labels == 1),
                ("negatives", labels == 0),
                ("unknown", labels < 0),
            ):
                entry[name] += int(mask.sum())
        storage = json.loads(Path(run["best"]["index"]).read_text())["storage"]
        runs.append(
            dict(
                seed=seed,
                suite=str(root),
                selected_epoch=run["best"]["epoch"] + 1,
                final_metrics=run["final"]["metrics"],
                selected=detail,
                training_by_family=training,
                checkpoints=checkpoints,
                selected_final_predictions_sha256=prediction_hashes,
                selected_predictions_sha256=file_hash(directory / storage["file"]),
            )
        )
        print(
            f"seed {seed}: selected epoch {runs[-1]['selected_epoch']}; saved metrics reproduced",
            flush=True,
        )

    def scalar(run, head):
        return run["selected"]["aggregate"][head].get("frame_ap")

    values = dict(
        aggregate_ap=[scalar(r, "classification") for r in runs],
        recording_macro_ap=[r["selected"]["recording_macro_ap"] for r in runs],
        non_dos_ap=[
            r["selected"]["non_dos"]["classification"].get("frame_ap") for r in runs
        ],
    )
    variability = {
        k: dict(
            values=v,
            mean=float(np.mean(v)),
            minimum=min(v),
            maximum=max(v),
            sample_sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
        )
        for k, v in values.items()
        if all(x is not None for x in v)
    }
    return dict(
        status="complete",
        created_at=datetime.now(UTC).isoformat(),
        runs=runs,
        descriptive_seed_variability=variability,
        promotion_eligible=False,
        interpretation="Repeated source selection results, not independent confirmation or calibrated alert rates. No frame-IID intervals.",
        selection="Maximum aggregate classification AP; earliest epoch on ties, separately per seed. Every subgroup uses that epoch.",
        non_dos_definition="Exclude whole reviewed dos captures; include all remaining validation captures, including normal exposure.",
        budgets="Diagnostic thresholds from verified-normal selection captures only; conservative ties. Unsupported positives remain misses.",
    )


def markdown(report):
    lines = [
        "# Pooled seed repeatability",
        "",
        report["interpretation"],
        "",
        report["selection"],
        "",
        "| Seed | Epoch | Aggregate AP | Recording macro AP | Non-DoS AP | Family macro AP | Payload AP | Final AP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        s = run["selected"]
        values = [
            s["aggregate"]["classification"]["frame_ap"],
            s["recording_macro_ap"],
            s["non_dos"]["classification"]["frame_ap"],
            s["family_macro_ap"],
            s["aggregate"].get("payload", {}).get("frame_ap"),
            run["final_metrics"]["classification_frame_ap"],
        ]
        lines.append(
            f"| {run['seed']} | {run['selected_epoch']} | "
            + " | ".join("unavailable" if v is None else f"{v:.6f}" for v in values)
            + " |"
        )
    for grouping in ("by_family", "by_recording"):
        lines += [
            "",
            f"## {grouping.removeprefix('by_').title()} AP at each seed's selected epoch",
            "",
            "| Group | "
            + " | ".join(f"Seed {r['seed']}" for r in report["runs"])
            + " |",
            "| --- | " + " | ".join("---:" for _ in report["runs"]) + " |",
        ]
        for key in report["runs"][0]["selected"][grouping]:
            values = [
                r["selected"][grouping][key]["classification"].get("frame_ap")
                for r in report["runs"]
            ]
            lines.append(
                f"| {key} | "
                + " | ".join("undefined" if v is None else f"{v:.6f}" for v in values)
                + " |"
            )
    lines += [
        "",
        report["non_dos_definition"],
        "",
        report["budgets"],
        "",
        "Full counts, payload/common-support AP, score distributions, head disagreement, support strata, training-family exposure and checkpoint hashes are in repeat-results.json.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "run full saved-score analysis inside a CPU Slurm allocation"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    report = repeat_report(args.suite)
    report["script_sha256"] = file_hash(Path(__file__))
    (args.output / "repeat-results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "repeat-results.md").write_text(markdown(report))
    print(args.output / "repeat-results.md", flush=True)


if __name__ == "__main__":
    main()
