"""Matched-model studies and frozen-transfer audits through the shared CLI."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from graphids.cli.app import app, require_allocation
from graphids.comparison.methods import AssessmentMethod, SourceMethod

comparison = typer.Typer(
    help="Prepare, train and assess matched source models.", no_args_is_help=True
)
audit = typer.Typer(
    help="Audit frozen transfer inputs and bounded replay.", no_args_is_help=True
)
app.add_typer(comparison, name="comparison")
comparison.add_typer(audit, name="audit")


class Mode(StrEnum):
    frozen = "frozen"
    normal_calibrated = "normal_calibrated"


class Axis(StrEnum):
    vehicle = "vehicle"
    corpus = "corpus"


class Device(StrEnum):
    cpu = "cpu"
    cuda = "cuda"


def show_result(result: Mapping[str, object]) -> None:
    typer.echo(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("runs", "population", "caches", "inputs", "implementation")
            },
            indent=2,
        )
    )


@comparison.command("prepare")
def prepare(config: Path, output: Path) -> None:
    """Freeze the source study, inputs and configuration."""
    require_allocation()
    from graphids.comparison.study import prepare as prepare_study

    show_result(prepare_study(config.resolve(), output.resolve()))


@comparison.command("verify")
def verify(root: Path) -> None:
    """Verify the frozen study and source data."""
    require_allocation()
    from graphids.comparison.study import load_study

    load_study(root, verify_data=True)
    show_result(dict(status="verified"))


@comparison.command("train")
def train(
    root: Path,
    method: Annotated[SourceMethod, typer.Option()],
    seed: int = 42,
    device: Device = Device.cpu,
) -> None:
    """Fit one source method without target access."""
    require_allocation()
    from graphids.comparison.training import train as train_model

    show_result(train_model(root, method.value, seed, device.value))


@comparison.command("benchmark")
def benchmark(root: Path, device: Device = Device.cuda) -> None:
    """Run the bounded source throughput/memory benchmark."""
    require_allocation()
    from graphids.comparison.training import benchmark as benchmark_model

    show_result(benchmark_model(root, device.value))


@comparison.command("report")
def report(root: Path, output: Path | None = None) -> None:
    """Inspect study status, or publish a complete source summary with --output."""
    require_allocation()
    from graphids.comparison.reporting import summarize_source
    from graphids.comparison.study import report_study

    show_result(summarize_source(root, output) if output else report_study(root))


@comparison.command("replay-summary")
def replay_summary(
    root: Path,
    receipt: Annotated[list[Path], typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Require complete exact checkpoint replay receipts."""
    require_allocation()
    from graphids.comparison.reporting import summarize_replays

    show_result(summarize_replays(root, receipt, output))


@comparison.command("readiness")
def readiness(
    root: Path,
    roster: Annotated[Path, typer.Option()],
    mode: Annotated[Mode, typer.Option()],
    axis: Annotated[Axis, typer.Option()],
    corpus_map: Path | None = None,
) -> None:
    """Check acquisition provenance before assessment."""
    require_allocation()
    from graphids.comparison.assessment import readiness as check_readiness

    corpus = json.loads(corpus_map.read_text()) if corpus_map else None
    result, _ = check_readiness(root, roster, mode.value, axis.value, corpus)
    show_result(result)


@comparison.command("assess")
def assess(
    root: Path,
    method: Annotated[AssessmentMethod, typer.Option()],
    roster: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    mode: Annotated[Mode, typer.Option()],
    axis: Annotated[Axis, typer.Option()],
    seed: int = 42,
    device: Device = Device.cpu,
    corpus_map: Path | None = None,
    execution_limits: Path | None = None,
) -> None:
    """Score a reviewed roster using the declared frozen source checkpoint."""
    require_allocation()
    from graphids.comparison.assessment import assess as assess_model

    assess_model(
        root,
        method.value,
        seed,
        roster,
        output,
        mode.value,
        axis.value,
        corpus_map,
        device.value,
        execution_limits=execution_limits,
    )
    show_result(dict(status="complete"))


@comparison.command("uncertainty")
def uncertainty(
    root: Path,
    roster: Annotated[Path, typer.Option()],
    protocol: Annotated[Path, typer.Option()],
    graph_mamba: Annotated[Path, typer.Option()],
    gru: Annotated[Path, typer.Option()],
    histogram: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    corpus_map: Path | None = None,
) -> None:
    """Publish the locked paired acquisition analysis."""
    require_allocation()
    from graphids.comparison.uncertainty import analyze_assessments

    show_result(
        analyze_assessments(
            root,
            roster,
            protocol,
            dict(graph_mamba=graph_mamba, gru=gru, histogram=histogram),
            output,
            corpus_map=corpus_map,
        )
    )


@audit.command("prepare")
def prepare_audit(
    study: Annotated[Path, typer.Option()],
    assessment: Annotated[Path, typer.Option()],
    ingestion: Annotated[Path, typer.Option()],
    source_audit: Annotated[Path, typer.Option()],
    protocol: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Bind the original source/target inputs and audit implementation."""
    require_allocation()
    from graphids.comparison.audit import prepare_audit as prepare_plan

    prepare_plan(study, assessment, ingestion, source_audit, protocol, output)


@audit.command("inputs")
def inputs(
    plan: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Verify full physical rows and declared feature/distribution samples."""
    require_allocation()
    from graphids.comparison.audit import audit_inputs

    audit_inputs(plan, output=output, workers=workers)


@audit.command("replay")
def replay(
    plan: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    device: Annotated[Device, typer.Option()],
) -> None:
    """Require exact saved float32 scores over original recording prefixes."""
    require_allocation()
    from graphids.comparison.audit import replay_prefixes

    replay_prefixes(plan, output=output, device=device.value)


@audit.command("summary")
def audit_summary(
    plan: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    inputs: Annotated[Path, typer.Option()],
    cpu_replay: Annotated[Path, typer.Option()],
    cuda_replay: Annotated[Path, typer.Option()],
) -> None:
    """Certify only a complete, matching set of audit receipts."""
    require_allocation()
    from graphids.comparison.audit import summarize_audit

    summarize_audit(
        plan,
        output=output,
        inputs=inputs,
        cpu_replay=cpu_replay,
        cuda_replay=cuda_replay,
    )
