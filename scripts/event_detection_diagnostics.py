"""Source-only Pareto frontiers and frozen-score error attribution in CPU Slurm.

Writes a new directory. Does not fit, promote policies, or open target traffic.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import yaml

from graphids.artifacts import link, verify_link
from graphids.detection import PRIMARY_RATE, Policy, apply_policy
from graphids.detection_diagnostics import (
    TradeoffConstraints,
    attribute_recording,
    tradeoff_report,
)
from graphids.detection_io import load_normal_profiles, read_evidence, write_json


def plot_frontier(frontier, output):
    """Optional scientific figure; Matplotlib is needed only with --plot."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    points = frontier["points"]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for loss, color, label in (
        (False, "#217864", "No DoS TP loss"),
        (True, "#bc6c25", "Loses DoS TP"),
    ):
        selected = [p for p in points if bool(p["dos_tp_loss"]) == loss]
        ax.scatter(
            [p["all_negative_fp"] for p in selected],
            [100 * p["non_dos_recall"] for p in selected],
            c=color,
            label=label,
            alpha=0.8,
        )
    for key, style, label in (
        ("unconstrained_frontier", "--", "Unconstrained frontier"),
        ("no_dos_loss_frontier", "-", "Frontier with no DoS TP loss"),
    ):
        curve = sorted(
            (p for p in points if p["identifier"] in frontier[key]),
            key=lambda p: p["all_negative_fp"],
        )
        ax.plot(
            [p["all_negative_fp"] for p in curve],
            [100 * p["non_dos_recall"] for p in curve],
            style,
            color="#444444",
            alpha=0.7,
            label=label,
        )
    annotations = {
        frontier["baseline"]: "Classifier + novelty",
        frontier["original_selected"]["identifier"]: "Original selection",
    }
    if frontier["recommendation"] is not None:
        annotations[frontier["recommendation"]["identifier"]] = (
            "Constrained recommendation"
        )
    for point in points:
        if point["identifier"] in annotations:
            ax.annotate(
                annotations[point["identifier"]],
                (point["all_negative_fp"], 100 * point["non_dos_recall"]),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8,
            )
    ax.set(
        xlabel="False-positive frames across all validation negatives",
        ylabel="Non-DoS frame recall (%)",
        title="Reused source validation: recall / FP tradeoff",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    for suffix in ("svg", "pdf"):
        fig.savefig(output / f"frontier.{suffix}")
    plt.close(fig)


def diagnostics(
    report_path,
    output,
    *,
    candidate=None,
    rate=PRIMARY_RATE,
    constraints=None,
    near_attack_seconds=0.1,
    examples_per_category=3,
    frontier_only=False,
    plot=False,
    report_sha256=None,
):
    identity = link(report_path)
    if report_sha256 is not None and identity["sha256"] != report_sha256:
        raise ValueError("source report hash differs")
    source_report = json.loads(report_path.read_text())
    if source_report.get("status") != "complete":
        raise ValueError("complete source report required")
    system_path = verify_link(source_report["system"])
    system = json.loads(system_path.read_text())
    if system.get("stage") != "source_diagnostic":
        raise ValueError(
            "diagnostics require a source-only system, not assessment data"
        )
    frontier = tradeoff_report(source_report, rate=rate, constraints=constraints)
    candidate = candidate or frontier["original_selected"]["identifier"]
    points = {p["identifier"]: p for p in frontier["points"]}
    if candidate not in points:
        raise ValueError("candidate must be an existing feasible policy at this budget")
    baseline = Policy(**points[frontier["baseline"]]["policy"])
    policy = Policy(**points[candidate]["policy"])
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source_report=identity,
        parent_system=source_report["system"],
        rate=rate,
        baseline=baseline.identifier,
        diagnosed_candidate=policy.identifier,
        near_attack_seconds=near_attack_seconds,
        examples_per_category=examples_per_category,
        frontier_only=frontier_only,
        constraints=constraints.model_dump() if constraints is not None else None,
        post_hoc_source_analysis=True,
        policy_promotion=False,
    )
    write_json(output / "protocol.json", protocol)
    result = dict(
        status="complete",
        protocol=protocol,
        frontier=frontier,
        attribution=None,
        interpretation="Post-hoc reused-source diagnostics. No policy promotion, fitting, independent confirmation, or incident-label inference.",
    )
    if not frontier_only:
        from graphids.data.events import EventRecording
        from scripts.event_repeat_report import checkpoint_manifest, source_caches

        config = yaml.safe_load(
            verify_link(system["classifier"]["configuration"]).read_text()
        )
        if checkpoint_manifest(config).digest != system["source_manifest_digest"]:
            raise ValueError("source configuration/manifest differs")
        source = source_caches(config)
        records = {
            key: EventRecording(
                Path(config["config"]["data"]["cache_root"])
                / f"event-v1-{row['digest']}",
                local_context=True,
            )
            for key, row in source.items()
            if row["recording"].role == "val_query"
        }
        evidence = read_evidence(system["evidence"], records)
        timing, _ = load_normal_profiles(system["profiles"])
        expected_rows = {
            r["identifier"]: r
            for r in source_report["candidates"]
            if r["policy"]["rate"] == rate and r["policy"]["feasible"]
        }
        attribution = []
        for key, events in records.items():
            for chosen in (baseline, policy):
                predicted, _ = apply_policy(evidence[key], chosen)
                labels = events.arrays["labels"]
                expected = expected_rows[chosen.identifier]["by_recording"][key]
                if (
                    int((predicted & (labels == 1)).sum()) != expected["tp"]
                    or int((predicted & (labels == 0)).sum()) != expected["fp"]
                    or events.count != expected["physical_rows"]
                ):
                    raise ValueError("frozen decisions do not reproduce source report")
            row = attribute_recording(
                events,
                evidence[key],
                baseline,
                policy,
                timing,
                near_attack_seconds=near_attack_seconds,
                examples_per_category=examples_per_category,
            )
            row["family"] = source[key]["family"]
            attribution.append(row)
        result["attribution"] = attribution
        result["proximity_reference"] = (
            "Nearest labeled positive frame in this recording; future labels are retrospective metadata only, not model inputs or trusted incident intervals."
        )
        groups = [
            dict(
                recording=row["recording"],
                vehicle=row["vehicle"],
                family=row["family"],
                **group,
            )
            for row in attribution
            for group in row["groups"]
        ]
        with (output / "attribution.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
            writer.writeheader()
            writer.writerows(groups)
    columns = (
        "identifier",
        "non_dos_tp",
        "non_dos_positives",
        "non_dos_recall",
        "dos_tp",
        "dos_tp_loss",
        "all_negative_fp",
        "normal_fp",
        "attack_recording_fp",
        "on_unconstrained_frontier",
        "on_no_dos_loss_frontier",
    )
    with (output / "frontier.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(frontier["points"])
    if plot:
        plot_frontier(frontier, output)
    lines = [
        "# Source detector tradeoffs and error attribution",
        "",
        result["interpretation"],
        "",
        "The original selected policy is preserved. No new policy is exported.",
        "",
        "| Policy | Non-DoS recall | All-negative FP | Normal FP | DoS TP loss | No-loss frontier |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    lines += [
        f"| {p['identifier']} | {100 * p['non_dos_recall']:.4f}% | {p['all_negative_fp']} | {p['normal_fp']} | {p['dos_tp_loss']} | {p['on_no_dos_loss_frontier']} |"
        for p in sorted(
            frontier["points"], key=lambda p: (p["all_negative_fp"], p["identifier"])
        )
    ]
    if constraints is None:
        lines += [
            "",
            "No constrained recommendation: an explicit FP-increase cap is required.",
        ]
    else:
        lines += [
            "",
            f"Explicit source constraints: {constraints.model_dump()}. Recommendation: {frontier['recommendation']}.",
        ]
    if result["attribution"] is not None:
        lines += [
            "",
            "## Changed detections relative to classifier plus novelty",
            "",
            "| Recording | New FP | Removed FP | Gained TP | Lost TP | Remaining misses |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {row['recording']} | {row['summary']['new_fp']} | {row['summary']['removed_fp']} | {row['summary']['gained_tp']} | {row['summary']['lost_tp']} | {row['summary']['remaining_miss']} |"
            for row in result["attribution"]
        ]
        lines += [
            "",
            result["proximity_reference"],
            "",
            "Directions compare clipped log gaps with the normal-training median. Group counts include support and unknown labels. Examples are the earliest rows per category, not a representative sample.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    from graphids.exp.slurm import dependency_versions
    from graphids.paths import PROJECT_ROOT
    from scripts.event_model_gate import source_provenance

    head, diff, hashes = source_provenance(PROJECT_ROOT)
    write_json(output / "source-sha256.json", hashes)
    write_json(output / "dependency-versions.json", dependency_versions())
    (output / "working-tree.diff").write_bytes(diff)
    result["provenance"] = dict(
        git_head=head,
        source_hashes=link(output / "source-sha256.json"),
        dependencies=link(output / "dependency-versions.json"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    write_json(output / "report.json", result)
    write_json(
        output / "artifact-sha256.json",
        {
            str(p.relative_to(output)): link(p)["sha256"]
            for p in output.iterdir()
            if p.is_file()
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--max-fp-increase", type=float)
    parser.add_argument("--max-dos-tp-loss", type=int, default=0)
    parser.add_argument("--near-attack-seconds", type=float, default=0.1)
    parser.add_argument("--examples-per-category", type=int, default=3)
    parser.add_argument("--frontier-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("run source diagnostics inside a CPU Slurm allocation")
    if args.max_fp_increase is None and args.max_dos_tp_loss:
        parser.error("--max-dos-tp-loss requires an explicit --max-fp-increase")
    constraints = (
        TradeoffConstraints(
            max_fp_increase=args.max_fp_increase, max_dos_tp_loss=args.max_dos_tp_loss
        )
        if args.max_fp_increase is not None
        else None
    )
    report = diagnostics(
        args.report.resolve(),
        args.output.resolve(),
        candidate=args.candidate,
        constraints=constraints,
        near_attack_seconds=args.near_attack_seconds,
        examples_per_category=args.examples_per_category,
        frontier_only=args.frontier_only,
        plot=args.plot,
        report_sha256=args.report_sha256,
    )
    print(
        json.dumps(
            dict(
                status=report["status"],
                output=str(args.output),
                recommendation=report["frontier"]["recommendation"],
            )
        )
    )


if __name__ == "__main__":
    main()
