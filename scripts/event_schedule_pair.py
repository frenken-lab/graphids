"""Freeze, submit and report the matched recording/interleaved 100-epoch pair.

Run preparation and reporting in Slurm. Submission only queues frozen jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import statistics
from pathlib import Path

from graphids._fs import atomic_write_json, file_hash
from graphids.evaluation import prediction_storage_bytes
from graphids.exp.config import ExperimentConfig
from graphids.exp.slurm import submit_script
from graphids.paths import PROJECT_ROOT
from scripts import event_quality_suite as quality

ARMS = ("recording", "interleaved")


def schedule_audit(dataset):
    """Audit metadata only; retain a canonical hash of every chunk's loss weights."""
    coverage, weights, sequence = {}, [], []
    active, streak, longest = 0, 0, 0
    for step, groups in enumerate(dataset.windows):
        nc = npayload = 0
        for group in groups:
            for index, start, stop in group:
                events = dataset.recordings[index]
                nc += int((events.arrays["labels"][start:stop] >= 0).sum())
                if (
                    events.recording.verified_normal
                    and events.recording.payload_length_verified
                ):
                    npayload += int(events.arrays["lengths"][start:stop].sum())
        active += npayload > 0
        streak = 0 if npayload else streak + 1
        longest = max(longest, streak)
        for group in groups:
            for index, start, stop in group:
                rec = dataset.recordings[index].recording.key
                if start != coverage.get(rec, 0):
                    raise ValueError("noncontiguous or duplicated schedule rows")
                coverage[rec] = stop
                denom = dataset.reference_denominators.get(
                    (index, start, stop), (max(1, nc), max(1, npayload))
                )
                weights.append((rec, start, stop, *denom))
                sequence.append((step, rec, start, stop))
    if coverage != {r.recording.key: r.count for r in dataset.recordings}:
        raise ValueError("incomplete schedule coverage")
    return dict(
        optimizer_steps=len(dataset),
        chunks=len(weights),
        coverage=coverage,
        frames=sum(coverage.values()),
        payload_active_windows=active,
        longest_classifier_only_streak=longest,
        classifier_only_tail=streak,
        weight_sha256=hashlib.sha256(json.dumps(sorted(weights)).encode()).hexdigest(),
        schedule_sha256=hashlib.sha256(json.dumps(sequence).encode()).hexdigest(),
    )


def verify(root):
    for arm in ARMS:
        quality.verify(root / arm)
    for name, digest in json.loads(
        (root / "pair-artifact-sha256.json").read_text()
    ).items():
        if file_hash(root / name) != digest:
            raise ValueError(f"frozen pair input changed: {name}")


def prepare(root, *, presets=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("prepare in a Slurm allocation")
    if (root / "pair.json").exists():
        raise FileExistsError("pair already prepared or partially prepared")
    root.mkdir(parents=True, exist_ok=True)
    presets = presets or {
        arm: PROJECT_ROOT / f"configs/experiments/graph_mamba_events_schedule_{arm}.yml"
        for arm in ARMS
    }
    base = ExperimentConfig.from_yaml(presets["recording"])
    population = quality.cohort(base.model_dump(mode="json"))
    epochs = base.config["trainer"]["max_epochs"]
    required = 2 * prediction_storage_bytes(
        base.model_dump(mode="json"), population["validation_rows"]
    )
    if shutil.disk_usage(root).free < required * 1.2 + 2 * 1024**3:
        raise ValueError("insufficient space for both complete prediction histories")
    pair = dict(status="preparing", root=str(root), arms={})
    atomic_write_json(root / "pair.json", pair)
    (root / "slurm/scripts").mkdir(parents=True)
    quality.freeze_source(root)
    configs = []
    config_paths = []
    for arm in ARMS:
        suite = quality.prepare(
            root / arm,
            presets[arm],
            shared_root=root,
        )
        pair["arms"][arm] = dict(
            root=str(root / arm), training_job=suite["training_jobs"][0]
        )
        config_paths.append(suite["training_jobs"][0]["config"])
        atomic_write_json(root / "pair.json", pair)
        cfg = ExperimentConfig.from_yaml(
            suite["training_jobs"][0]["config"]
        ).model_dump(mode="json")
        cfg.pop("experiment_name")
        if cfg["config"]["data"].pop("training_schedule") != arm:
            raise ValueError("arm schedule differs")
        cfg["config"]["data"].pop("manifest_path")
        configs.append(cfg)
    if configs[0] != configs[1]:
        raise ValueError("pair differs beyond schedule and output/manifest locations")
    for name in (
        "training-cohort.json",
        "training-manifest.json",
        "dependency-versions.json",
    ):
        if file_hash(root / ARMS[0] / name) != file_hash(root / ARMS[1] / name):
            raise ValueError(f"pair inputs differ: {name}")
    sources = [
        json.loads((root / arm / "source-sha256.json").read_text()) for arm in ARMS
    ]
    if {k: v for k, v in sources[0].items() if k != ".env"} != {
        k: v for k, v in sources[1].items() if k != ".env"
    }:
        raise ValueError("runtime snapshots differ")
    from graphids.data.events import (
        EventRecording,
        EventStreamWindows,
        materialize_events,
    )
    from graphids.data.recordings import CANRecordingManifest

    data = configs[0]["config"]["data"]
    manifest = CANRecordingManifest.load(
        root / ARMS[0] / "training-manifest.json", verify_files=False
    )
    events = [
        EventRecording(
            materialize_events(rec, Path(data["cache_root"])), local_context=True
        )
        for rec in manifest.records
        if rec.role == "train_query" and rec.dataset in data["datasets"]
    ]
    audits = {
        arm: schedule_audit(
            EventStreamWindows(
                events,
                data["chunk_events"],
                data["stream_batch_size"],
                data["effective_batch_events"],
                training_schedule=arm,
            )
        )
        for arm in ARMS
    }
    for key in ("optimizer_steps", "chunks", "coverage", "frames", "weight_sha256"):
        if audits[ARMS[0]][key] != audits[ARMS[1]][key]:
            raise ValueError(f"unmatched training exposure or objective weights: {key}")
    atomic_write_json(root / "schedule-audit.json", audits)
    protocol = dict(
        seed=base.seed,
        epochs=epochs,
        only_treatment="Chronological interleaving of independent recordings",
        matched="Initial model configuration, source, cohort, chunk boundaries, steps and every chunk loss denominator",
        selection="Aggregate validation classifier AP; earliest tie. Separately retain a payload-AP-selected full checkpoint.",
        monitoring="Every-step loss/global clipping; shared task gradients every eight windows plus the final window.",
        assessment="Family/non-DoS/recording AP at the aggregate-selected epoch; all-epoch classification/payload curves; last-20-epoch stability.",
        limits="One matched seed; reused source selection data; no targets, new threshold fitting or automatic promotion.",
        expected_prediction_bytes=required,
        schedules=audits,
    )
    atomic_write_json(root / "protocol.json", protocol)
    source = root / "source"
    gate_command = shlex.join(
        [
            str(source / ".venv/bin/python"),
            "scripts/event_model_gate.py",
            "--mode",
            "gpu",
            "--output",
            str(root / "candidate-gate"),
            "--config",
            *config_paths,
            "--repeats",
            "1",
            "--no-profiles",
            "--chunks",
            "8",
            "--streams",
            "1",
            "--events-per-recording",
            "32",
            "--effective-events",
            "32",
            "--max-microbatch-events",
            "32",
        ]
    )
    gate_script = Path(
        quality.job_script(
            root,
            "schedule-gate",
            [gate_command],
            resources=base.resources,
            gpu=True,
            verify_module="scripts.event_schedule_pair",
        )
    )
    pair["gate"] = dict(
        script=str(gate_script), cluster=base.resources.cluster, phase="candidate"
    )
    command = shlex.join(
        [
            str(source / ".venv/bin/python"),
            "-m",
            "scripts.event_schedule_pair",
            "report",
            str(root),
            "--require-complete",
        ]
    )
    script = Path(
        quality.job_script(
            root,
            "schedule-comparison",
            [command],
            resources=base.resources,
            verify_module="scripts.event_schedule_pair",
        )
    )
    pair["comparison"] = dict(script=str(script), cluster=base.resources.cluster)
    frozen = {
        str(path.relative_to(root)): file_hash(path)
        for path in (
            root / "protocol.json",
            root / "schedule-audit.json",
            gate_script,
            script,
        )
    }
    atomic_write_json(root / "pair-artifact-sha256.json", frozen)
    pair["status"] = "prepared"
    atomic_write_json(root / "pair.json", pair)
    verify(root)
    return pair


def submit(root):
    verify(root)
    pair = json.loads((root / "pair.json").read_text())
    if pair["status"] != "prepared":
        raise ValueError("pair already submitted or partially submitted")
    pair["status"] = "submitting"
    atomic_write_json(root / "pair.json", pair)

    def queue(entry, dependency=None):
        receipt = submit_script(entry["script"], dependency=dependency)
        entry.update(job_id=receipt.job_id, command=list(receipt.command))
        atomic_write_json(root / "pair.json", pair)
        return receipt.job_id

    try:
        gate_id = queue(pair["gate"])
        fit_ids = []
        for arm in ARMS:
            entry = pair["arms"][arm]["training_job"]
            fit_ids.append(queue(entry, f"afterok:{gate_id}"))
            suite_path = root / arm / "suite.json"
            suite = json.loads(suite_path.read_text())
            suite.update(status="submitted", gates=[dict(pair["gate"])])
            suite["training_jobs"] = [dict(entry)]
            atomic_write_json(suite_path, suite)
        queue(pair["comparison"], "afterany:" + ":".join(fit_ids))
        pair["status"] = "submitted"
    except Exception as exc:
        pair.update(status="submission_incomplete", error=repr(exc))
        raise
    finally:
        atomic_write_json(root / "pair.json", pair)
    return pair


def gradient_report(run_dir, epochs, steps):
    rows = [
        json.loads(line)
        for line in (run_dir / ".graphids/objective-gradients.jsonl")
        .read_text()
        .splitlines()
    ]
    if [r["optimizer_step"] for r in rows] != list(range(1, epochs * steps + 1)):
        raise ValueError("gradient log has missing or duplicate optimizer windows")
    if [r["epoch"] for r in rows] != [
        epoch for epoch in range(1, epochs + 1) for _ in range(steps)
    ]:
        raise ValueError("gradient-log epochs differ from protocol")
    measured = [r for r in rows if r.get("shared_cosine") is not None]
    metadata = json.loads(
        (run_dir / ".graphids/objective-gradient-metadata.json").read_text()
    )
    return dict(
        metadata=metadata,
        optimizer_windows=len(rows),
        clipping=(
            dict(
                fraction=sum(r["clipping_scale"] < 1 for r in rows) / len(rows),
                median_scale=statistics.median(r["clipping_scale"] for r in rows),
            )
            if rows and all("clipping_scale" in r for r in rows)
            else None
        ),
        joint_gradient_observations=len(measured),
        conflicting_joint_observations=sum(r["shared_cosine"] < 0 for r in measured),
        epochs=[
            dict(
                epoch=epoch,
                payload_active_windows=sum(
                    r["payload_targets"] > 0 for r in rows if r["epoch"] == epoch
                ),
                conflicting_joint_observations=sum(
                    r["shared_cosine"] < 0 for r in measured if r["epoch"] == epoch
                ),
            )
            for epoch in range(1, epochs + 1)
        ],
    )


def report(root):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("report in a Slurm allocation")
    from scripts.event_repeat_report import repeat_report

    verify(root)
    protocol = json.loads((root / "protocol.json").read_text())
    result = dict(status="incomplete", protocol=protocol, arms={})
    for arm in ARMS:
        quality.status(root / arm)
    for arm in ARMS:
        diagnostic = repeat_report([root / arm])
        arm_report = quality.suite_report(root / arm / "suite.json")["arms"][0]
        run_dir = Path(arm_report["run_dir"])
        gradients = gradient_report(
            run_dir, protocol["epochs"], protocol["schedules"][arm]["optimizer_steps"]
        )
        payload_winner = max(
            arm_report["learning_curve"], key=lambda e: e["metrics"]["payload_frame_ap"]
        )
        payload_files = list((run_dir / "checkpoints/payload").glob("*.ckpt"))
        if len(payload_files) != 1:
            raise ValueError("expected one retained payload checkpoint")
        (payload_path,) = payload_files
        digest = file_hash(payload_path)
        if digest != payload_path.with_suffix(".ckpt.sha256").read_text().strip():
            raise ValueError("payload checkpoint sidecar differs")
        import torch

        payload_saved = torch.load(payload_path, map_location="cpu", weights_only=False)
        if payload_saved["epoch"] != payload_winner["epoch"]:
            raise ValueError("payload-selected checkpoint epoch differs from curve")
        selected = next(
            p
            for p in diagnostic["runs"][0]["checkpoints"]
            if p["epoch"] == arm_report["best"]["epoch"]
        )
        selected_saved = torch.load(
            selected["path"], map_location="cpu", weights_only=False
        )
        if (
            payload_saved["event_input_contract"]
            != selected_saved["event_input_contract"]
        ):
            raise ValueError(
                "payload checkpoint model/source/schedule identity differs"
            )
        if (
            payload_saved["global_step"]
            != (payload_winner["epoch"] + 1)
            * protocol["schedules"][arm]["optimizer_steps"]
        ):
            raise ValueError("payload checkpoint optimizer budget differs")
        tail = [
            e["metrics"]["classification_frame_ap"]
            for e in arm_report["learning_curve"][-20:]
        ]
        curve = arm_report["learning_curve"]
        payload_best = max(curve, key=lambda e: e["metrics"]["payload_frame_ap"])
        result["arms"][arm] = dict(
            diagnostics=diagnostic,
            gradients=gradients,
            payload_checkpoint=dict(
                path=str(payload_path), sha256=digest, epoch=payload_winner["epoch"] + 1
            ),
            learning_curve=arm_report["learning_curve"],
            last_20_epoch_classifier_ap=dict(
                mean=sum(tail) / len(tail), minimum=min(tail), maximum=max(tail)
            ),
            best_payload_ap=dict(
                epoch=payload_best["epoch"] + 1,
                value=payload_best["metrics"]["payload_frame_ap"],
            ),
            adjacent_epoch_classifier_ap_change=dict(
                median=(
                    statistics.median(
                        abs(
                            b["metrics"]["classification_frame_ap"]
                            - a["metrics"]["classification_frame_ap"]
                        )
                        for a, b in zip(curve, curve[1:])
                    )
                    if len(curve) > 1
                    else None
                ),
            ),
        )
    initial = [
        result["arms"][a]["gradients"]["metadata"]["initial_state_sha256"] for a in ARMS
    ]
    if initial[0] != initial[1]:
        raise ValueError("initial model states differ between arms")
    result.update(status="complete", initial_states_identical=True)
    atomic_write_json(root / "comparison-results.json", result, allow_nan=False)
    pair = json.loads((root / "pair.json").read_text())
    pair["status"] = "complete"
    atomic_write_json(root / "pair.json", pair)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "submit", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    for arm in ARMS:
        parser.add_argument(
            f"--{arm}-preset",
            type=Path,
            default=PROJECT_ROOT
            / f"configs/experiments/graph_mamba_events_schedule_{arm}.yml",
        )
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "verify":
        verify(root)
        print(f"verified frozen scheduling study: {root}")
        return
    try:
        if args.action == "prepare":
            result = prepare(
                root, presets={arm: getattr(args, f"{arm}_preset") for arm in ARMS}
            )
        else:
            result = {"submit": submit, "report": report}[args.action](root)
    except Exception as exc:
        if args.action == "report":
            atomic_write_json(
                root / "comparison-results.json",
                dict(status="incomplete", error=repr(exc)),
            )
            pair = json.loads((root / "pair.json").read_text())
            pair.update(status="incomplete", comparison_error=repr(exc))
            atomic_write_json(root / "pair.json", pair)
        raise
    if args.require_complete and result["status"] != "complete":
        raise SystemExit("pair is incomplete")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("arms", "protocol")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
