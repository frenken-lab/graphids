"""Assessment of an already frozen detector; source experiments are archived."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from graphids.cli.app import app, require_allocation


class Stage(StrEnum):
    prepare = "prepare"
    calibrate = "calibrate"
    evaluate = "evaluate"


class Phase(StrEnum):
    calibration = "calibration"
    evaluation = "evaluation"


@app.command("detector")
def detector(
    stage: Stage,
    system: Annotated[Path, typer.Option()],
    system_sha256: Annotated[str, typer.Option()],
    roster: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    cache_root: Path | None = None,
    phase: Phase = Phase.evaluation,
    device: str = "cuda",
    chunk_events: Annotated[int, typer.Option(min=1)] = 16384,
) -> None:
    """Prepare, calibrate or evaluate a reviewed frozen detector system."""
    if stage != Stage.prepare:
        require_allocation()
        if cache_root is None:
            raise typer.BadParameter("--cache-root required for calibration/evaluation")
    from graphids.detection.assessment import assessment

    report = assessment(
        system.resolve(),
        system_sha256,
        roster.resolve(),
        output.resolve(),
        phase=phase.value
        if stage == Stage.prepare
        else ("calibration" if stage == Stage.calibrate else "evaluation"),
        cache_root=cache_root,
        device=device,
        chunk_events=chunk_events,
        prepare=stage == Stage.prepare,
    )
    typer.echo(json.dumps({k: report[k] for k in ("status", "phase")}))
