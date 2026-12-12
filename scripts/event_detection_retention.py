"""Compare frozen source policies under family and recording TP retention.

Reads hash-bound reports only. Does not open traffic, fit or export a policy.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from graphids.artifacts import link, verify_link
from graphids.detection import PRIMARY_RATE
from graphids.detection_diagnostics import retention_report
from graphids.detection_io import write_json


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
            diagnostics=link(
                Path(__file__).parents[1] / "graphids/detection_diagnostics.py"
            ),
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
    write_json(
        output / "artifact-sha256.json",
        {p.name: link(p)["sha256"] for p in output.iterdir() if p.is_file()},
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--refinement-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.refinement is None) != (args.refinement_sha256 is None):
        parser.error("--refinement and --refinement-sha256 must be provided together")
    retention_analysis(
        dict(path=str(args.report.resolve()), sha256=args.report_sha256),
        args.output,
        refinement=dict(
            path=str(args.refinement.resolve()), sha256=args.refinement_sha256
        )
        if args.refinement is not None
        else None,
    )


if __name__ == "__main__":
    main()
