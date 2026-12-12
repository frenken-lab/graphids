"""Export completed source evidence and audit prospective evaluation metadata.

Run in a CPU Slurm allocation. Reads existing reports, their source artifact
hashes and saved inventory metadata; never opens raw candidate captures, trains
a model, scores targets, or approves a holdout. Output must be a new directory.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import statistics
from datetime import UTC, datetime
from pathlib import Path

from graphids._fs import file_hash
from graphids.data.inventory import audit_inventory

PUBLICATION = "event-publication-controls-20261123T171416Z"
TASKS = "event-task-sharing-20261123T145455Z"
NOVELTY = "event-novelty-ema-20261202T184751Z"
METRICS = (
    "aggregate_ap",
    "non_dos_ap",
    "family_macro_ap",
    "recording_macro_ap",
    "final_ap",
    "last20_mean",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_links(links, verified):
    """Check explicit artifact identities, deduplicating large source-score reads."""
    for entry in links:
        path, expected = entry["path"], entry["sha256"]
        if path not in verified:
            verified[path] = file_hash(Path(path))
        require(verified[path] == expected, f"evidence hash mismatch: {path}")


def objective_row(name, run, training):
    curve = run["learning_curve"]
    epochs = [r["epoch"] for r in curve]
    require(epochs == list(range(1, len(curve) + 1)), "incomplete learning curve")
    winner = max(curve, key=lambda r: r["ap"])
    require(
        run["selected_epoch"] == winner["epoch"], "selection is not earliest best AP"
    )
    require(
        run["aggregate"]["metrics"]["frame_ap"] == winner["ap"], "selected AP mismatch"
    )
    require(run["final_ap"] == curve[-1]["ap"], "final AP mismatch")
    by_epoch = training["by_epoch"]
    require(set(by_epoch) == set(map(str, epochs)), "missing training exposure")
    require(
        sum(e["updates"] for e in by_epoch.values()) == training["total_updates"],
        "optimizer update count mismatch",
    )
    return dict(
        name=name,
        seed=42,
        selected_epoch=winner["epoch"],
        aggregate_ap=winner["ap"],
        non_dos_ap=run["non_dos"]["metrics"]["frame_ap"],
        family_macro_ap=run["family_macro_ap"],
        recording_macro_ap=run["recording_macro_ap"],
        final_ap=run["final_ap"],
        last20_mean=statistics.mean(r["ap"] for r in curve[-20:]),
        total_updates=training["total_updates"],
        training_frames=sum(e["frames"] for e in by_epoch.values()),
        learning_curve=curve,
        families={k: v["metrics"] for k, v in run["by_family"].items()},
    )


def graph_summary(pairs):
    seeds = [p["seed"] for p in pairs]
    require(
        len(seeds) == len(set(seeds)) and len(seeds) >= 2, "independent seeds required"
    )
    summary = {}
    for metric in METRICS:
        graph = [p["graph"][metric] for p in pairs]
        no_graph = [p["no_graph"][metric] for p in pairs]
        delta = [g - n for g, n in zip(graph, no_graph, strict=True)]
        summary[metric] = dict(
            graph_mean=statistics.mean(graph),
            graph_sample_sd=statistics.stdev(graph),
            no_graph_mean=statistics.mean(no_graph),
            no_graph_sample_sd=statistics.stdev(no_graph),
            paired_graph_minus_no_graph=delta,
            delta_mean=statistics.mean(delta),
            delta_sample_sd=statistics.stdev(delta),
            positive_pairs=sum(d > 0 for d in delta),
        )
    return dict(seeds=seeds, metrics=summary)


def novelty_row(name, report, rate=0.0001):
    point = next(p for p in report["budget_points"] if p["requested_fpr"] == rate)
    require(point["combined_feasible"], "selected diagnostic budget is infeasible")

    def at_budget(group):
        return next(r for r in report[group]["budgets"] if r["requested_fpr"] == rate)

    total, normal = at_budget("aggregate"), at_budget("normal_exposure")
    fuzz = next(
        r
        for r in report["by_family"]["random_id_fuzzing"]["budgets"]
        if r["requested_fpr"] == rate
    )
    require(
        point["allowed_fp"] == math.floor(rate * point["normal_frames"]),
        "normal budget mismatch",
    )
    for decision in ("classifier", "combined_at_budget"):
        require(normal[decision]["fp"] <= point["allowed_fp"], "normal budget exceeded")
        require(
            normal[decision]["negatives"] == point["normal_frames"],
            "normal exposure mismatch",
        )
        require(
            total[decision]["physical_rows"] == report["physical_rows"],
            "score coverage mismatch",
        )
    return dict(
        name=name,
        selected_epoch=report["selected_epoch"],
        normal_budget=point,
        normal_decisions=normal,
        all_frame_decisions=total,
        fuzzing_decisions=fuzz,
        all_frame_novelty=report["aggregate"]["novelty"],
    )


def export(root, output):
    from scripts.event_model_gate import source_provenance

    require(
        bool(os.environ.get("SLURM_JOB_ID")), "export inside a CPU Slurm allocation"
    )
    require(not output.exists(), f"output already exists: {output}")
    names = {
        "tasks": f"{TASKS}/task-sharing-results.json",
        "components": f"{PUBLICATION}/component-results.json",
        "graph_repeats": f"{PUBLICATION}/weight1-repeats/repeat-results.json",
        "no_graph_repeats": f"{PUBLICATION}/no-graph-repeats/repeat-results.json",
        "inventory": f"{PUBLICATION}/ctat-inventory.json",
        "classifier_novelty": f"{NOVELTY}/classifier-novelty/report.json",
        "joint_novelty": f"{NOVELTY}/joint-novelty/report.json",
    }
    reports = {k: json.loads((root / v).read_text()) for k, v in names.items()}
    for name, report in reports.items():
        expected = (
            "metadata_inventory_complete_evaluation_pending_protocol_freeze"
            if name == "inventory"
            else "complete"
        )
        require(report["status"] == expected, f"incomplete input: {name}")
    verified = {}
    verify_links(
        [dict(path=str(root / v), sha256=file_hash(root / v)) for v in names.values()],
        verified,
    )
    verify_links(reports["components"]["input_reports"].values(), verified)
    verify_links(reports["inventory"]["inputs"].values(), verified)
    task = reports["tasks"]["comparisons"]["classification"]
    objectives = [
        objective_row(name, task[key], task[f"{key}_training"])
        for name, key in (
            ("Joint objective", "joint"),
            ("Classifier-only objective", "independent"),
        )
    ]
    require(
        task["joint_training"] == task["independent_training"],
        "unmatched classifier training exposure or initialization",
    )
    graph = graph_summary(reports["components"]["pairs"])
    pair42 = next(p for p in reports["components"]["pairs"] if p["seed"] == 42)
    require(
        all(pair42["graph"][m] == objectives[0][m] for m in METRICS),
        "joint source anchor mismatch",
    )
    novelty = []
    for name, key, objective in (
        ("Joint objective", "joint_novelty", objectives[0]),
        ("Classifier-only objective", "classifier_novelty", objectives[1]),
    ):
        report = reports[key]
        verify_links(
            [dict(path=p, sha256=h) for p, h in report["provenance"]["inputs"].items()],
            verified,
        )
        require(
            report["selected_epoch"] == objective["selected_epoch"],
            "novelty selected epoch mismatch",
        )
        require(
            report["aggregate"]["classifier"]["frame_ap"] == objective["aggregate_ap"],
            "novelty comparator AP mismatch",
        )
        novelty.append(novelty_row(name, report))
    anchors = {}
    joint42 = next(r for r in reports["graph_repeats"]["runs"] if r["seed"] == 42)
    for name, checkpoints, epoch in (
        ("historical_joint", joint42["checkpoints"], objectives[0]["selected_epoch"]),
        (
            "historical_classifier_only",
            task["checkpoints"],
            objectives[1]["selected_epoch"],
        ),
    ):
        selected = [c for c in checkpoints if c["epoch"] + 1 == epoch]
        require(len(selected) == 1, "ambiguous selected checkpoint")
        verify_links(selected, verified)
        anchors[name] = selected[0]
    readiness = audit_inventory(reports["inventory"])
    git_head, _, source_hashes = source_provenance(Path(__file__).resolve().parents[1])
    evidence = dict(
        schema_version=1,
        status="complete_source_evidence_only",
        created_at=datetime.now(UTC).isoformat(),
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        git_head=git_head,
        source_hashes=source_hashes,
        dependency_versions=dict(
            python=platform.python_version(),
            matplotlib=importlib.metadata.version("matplotlib"),
            numpy=importlib.metadata.version("numpy"),
        ),
        exporter_sha256=file_hash(Path(__file__)),
        inputs={
            k: dict(path=str(root / p), sha256=verified[str(root / p)])
            for k, p in names.items()
        },
        verified_artifact_hashes=verified,
        objectives=objectives,
        graph=graph,
        graph_pairs=[
            {k: p[k] for k in ("seed", "graph", "no_graph")}
            for p in reports["components"]["pairs"]
        ],
        novelty=novelty,
        evaluation_inventory=readiness["counts"],
        independent_evaluation_completed=False,
        fresh_classifier_core_quality_measured=False,
        ema_quality_measured=False,
    )
    protocol = dict(
        schema_version=1,
        status="specification_frozen_roster_unapproved",
        historical_checkpoint_anchors=anchors,
        use_existing_checkpoint_normalizers=True,
        target_adaptation=False,
        neural_refitting=False,
        primary_endpoint="Non-DoS frame AP on a prospectively approved injection cohort, reported per recording and vehicle with aggregate and family macro AP.",
        secondary_endpoints=[
            "Aggregate AP",
            "Recording macro AP",
            "Family macro AP",
            "Recall and FP counts at source-frozen thresholds",
            "Normal frame FP / normal frames and explicit exposure hours",
        ],
        source_diagnostic_operating_points=[
            dict(model=r["name"], **r["normal_budget"]) for r in novelty
        ],
        operating_point_limit="Thresholds reuse source validation and are not independent calibration. No target-based threshold selection or error-rate certification.",
        zero_shot_vehicle_transfer="Checkpoint parameters and timing buffers stay frozen; no target normal ID profile is fit. Novelty abstains for an unprofiled vehicle.",
        known_vehicle_novelty="Use only the existing verified-normal training profile for that same vehicle; report separately from unknown-vehicle transfer.",
        split_unit="Upstream acquisition/session and all derived attack/reuse variants; never random frames or folders.",
        reuse_audit="All known group, exact-hash and alias links are closed transitively. Absence of a known link is not proof of independence.",
        roster_requirements=[
            "Commit-pinned upstream acquisition identity and vehicle proof for every candidate.",
            "Prove no shared driving acquisition or attack-generation base across fitting, model selection, calibration and evaluation roles.",
            "Disclose all historical data/model/label inspection; previously inspected cohorts cannot be described as untouched.",
            "Resolve timestamp, payload and label defects using a documented provenance review before ingestion.",
            "Supply independent approved normal exposure for operational false-alarm claims; no original normal file remains an uninspected candidate in this inventory.",
            "Freeze the reviewed roster and evaluator source/checkpoint hashes before reading target scores.",
        ],
        modality_policy="Injection supports attacker-frame attribution. Suppression and masquerade are separate stress cases; all-zero suppression labels do not create verified-normal exposure.",
        uncertainty="If enough independent acquisitions exist, resample acquisitions/reuse groups, paired between methods; do not treat correlated frames or repeated seeds as independent captures.",
        missing_comparators="ID novelty and frozen timing/byte controls are available diagnostics. Mamba-specific superiority still needs a matched simpler temporal/non-temporal baseline before making that claim.",
        approved_roster=[],
        ready_for_evaluation=False,
    )
    output.mkdir(parents=True)
    for filename, data in (
        ("evidence.json", evidence),
        ("evaluation-readiness.json", readiness),
        ("evaluation-protocol.json", protocol),
    ):
        (output / filename).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    plot_curves(objectives, output)
    artifacts = {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / "artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    return evidence


def plot_curves(objectives, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "font.size": 9,
            "svg.fonttype": "none",
            "svg.hashsalt": "graphids-publication-v1",
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8), layout="constrained")
        for run, color in zip(objectives, ("#2563a6", "#c15a14"), strict=True):
            curve = run["learning_curve"]
            for ax in axes:
                ax.plot(
                    [r["epoch"] for r in curve],
                    [r["ap"] for r in curve],
                    color=color,
                    label=run["name"],
                    linewidth=1.2,
                )
                ax.set(
                    xlabel="Epoch", ylabel="Source-validation frame AP", ylim=(0, 1.02)
                )
                ax.grid(alpha=0.2)
                ax.spines[["right", "top"]].set_visible(False)
        axes[0].set(xlim=(1, 100), title="Full training trajectory")
        axes[1].set(
            xlim=(81, 100), ylim=(0.7, 1.0), title="Final 20 epochs (expanded scale)"
        )
        axes[1].set_xticks([81, 85, 90, 95, 100])
        axes[0].legend(loc="lower right", frameon=False)
        fig.savefig(output / "learning-curves.svg", metadata={"Date": None})
        fig.savefig(
            output / "learning-curves.pdf",
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.evidence_root.resolve(), args.output.resolve())
    print(
        json.dumps(
            dict(status=result["status"], inventory=result["evaluation_inventory"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
