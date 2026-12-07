"""Diagnostic reports and family/recording retention on frozen source results."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from graphids.detection.analysis import (
    attribute_recording,
    retention_report,
    tradeoff_report,
)
from graphids.detection.artifacts import (
    link,
    load_normal_profiles,
    read_evidence,
    verify_link,
    write_json,
)
from graphids.detection.core import PRIMARY_RATE, Policy, apply_policy
from graphids.detection.source import (
    load_source,
    publish_artifacts,
    publish_provenance,
    source_configuration,
)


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
        config = source_configuration(system)
        source, records = load_source(config, roles=("val_query",))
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
    head = publish_provenance(output)
    result["provenance"] = dict(
        git_head=head,
        source_hashes=link(output / "source-sha256.json"),
        dependencies=link(output / "dependency-versions.json"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    write_json(output / "report.json", result)
    publish_artifacts(output)
    return result


def retention_analysis(source, output, *, refinement=None, rate=PRIMARY_RATE):
    """Publish a source-only comparison against the original selected policy."""
    report = json.loads(verify_link(source).read_text())
    if report.get("status") != "complete":
        raise ValueError("complete source report required")
    system = json.loads(verify_link(report["system"]).read_text())
    if system.get("stage") != "source_diagnostic":
        raise ValueError("retention analysis requires a source-only system")
    rows = list(report["candidates"])
    if refinement is not None:
        added = json.loads(verify_link(refinement).read_text())
        protocol = added["protocol"]
        if (
            added.get("status") != "complete"
            or protocol["source_report"] != source
            or protocol["parent_system"] != report["system"]
            or protocol["post_hoc_source_analysis"] is not True
            or protocol["policy_promotion"] is not False
        ):
            raise ValueError("refinement must share the exact source report and system")
        rows.extend(added["candidates"])
    unique = {}
    for row in rows:
        if row["policy"]["rate"] != rate or not row["policy"]["feasible"]:
            continue
        prior = unique.get(row["identifier"])
        # Contribution fields can use a different comparator. Absolute counts,
        # cohorts and the frozen policy must agree for repeated references.
        signature = dict(policy=row["policy"])
        for axis in (
            "aggregate",
            "non_dos",
            "dos",
            "normal",
            "attack_recording_negatives",
            "by_family",
            "by_recording",
        ):
            values = row[axis] if axis.startswith("by_") else {axis: row[axis]}
            signature[axis] = {
                k: {
                    f: v[f]
                    for f in (
                        "physical_rows",
                        "positives",
                        "negatives",
                        "unknown",
                        "tp",
                        "fp",
                    )
                }
                for k, v in values.items()
            }
        if prior is not None and prior[1] != signature:
            raise ValueError("repeated candidate differs between source reports")
        unique[row["identifier"]] = (row, signature)
    selected = report["selected"][str(rate)]
    reference = unique[selected["identifier"]][0]
    if reference["policy"] != selected["policy"]:
        raise ValueError("original selected policy differs from candidate")
    comparison = retention_report(reference, [unique[k][0] for k in sorted(unique)])
    result = dict(
        status="complete",
        protocol=dict(
            source_report=source,
            refinement=refinement,
            parent_system=report["system"],
            rate=rate,
            requirement_under_analysis="zero TP-count loss in every family or every recording relative to original selection",
            acceptance_constraints_adopted=False,
            policy_promotion=False,
            independent_evaluation=False,
        ),
        comparison=comparison,
        interpretation="Post-hoc reused-source sensitivity analysis. Retained TP counts can conceal changes in detected frames. No acceptance rule or FP-increase cap is adopted.",
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        implementation=dict(
            script=link(Path(__file__)),
            diagnostics=link(Path(__file__).parents[1] / "analysis.py"),
        ),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", result)
    lines = [
        "# Source recall-retention sensitivity analysis",
        "",
        result["interpretation"],
        "",
        f"Reference: `{comparison['reference']}`. {len(comparison['points'])} feasible policies at rate {rate}.",
        "",
        "| Policy | Non-DoS TP | All-negative FP | Family TP losses | Recording TP losses |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for p in comparison["points"]:
        losses = [
            ", ".join(f"{k}: {v}" for k, v in p[f"{level}_tp_losses"].items()) or "None"
            for level in ("family", "recording")
        ]
        lines.append(
            f"| {p['identifier']} | {p['non_dos_tp']} | {p['all_negative_fp']} | {losses[0]} | {losses[1]} |"
        )
    for level in ("family", "recording"):
        lines.extend(
            [
                "",
                f"Policies retaining every {level}'s TP count: {comparison[f'{level}_retaining']}.",
                "",
                f"Retaining improvements in non-DoS TP and all-negative FP: {comparison[f'{level}_retaining_improvements']}.",
            ]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    publish_artifacts(output)
    return result
