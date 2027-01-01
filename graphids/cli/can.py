"""CAN recording audits, ingestion reviews and input provenance."""

from pathlib import Path
from typing import Annotated

import typer

from graphids.cli.app import app

can_app = typer.Typer(
    help="Audit CAN recording compatibility before constructing a reviewed manifest."
)
app.add_typer(can_app, name="can")


@can_app.command("audit")
def audit(
    output: Annotated[Path, typer.Option(help="JSON compatibility report destination")],
    raw_root: Annotated[
        Path | None,
        typer.Option(help="Raw dataset root; defaults to the lake raw directory"),
    ] = None,
) -> None:
    import json

    from graphids.data.recordings import audit_catalog
    from graphids.paths import lake_root, load_catalog

    raw_root = raw_root or Path(lake_root()) / "raw"
    report = audit_catalog(raw_root, load_catalog())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    typer.echo(
        f"Wrote {output}; provenance review and explicit recording roles are required before fitting."
    )


@can_app.command("verify-events")
def verify_events(
    config: Annotated[Path, typer.Option(help="Event experiment YAML")],
    output: Annotated[Path, typer.Option(help="Verification JSON destination")],
) -> None:
    """Verify every source frame against its reviewed CSV, in a Slurm allocation."""
    from graphids.data.verify import verify_events as verify

    result = verify(config, output)
    typer.echo(f"Verified {result['frames']} source frames; wrote {output}")


@can_app.command("source-audit")
def source_audit(
    manifest: Annotated[Path, typer.Option()],
    review_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    upstream_index: Path | None = None,
) -> None:
    """Recheck CTAT source correspondence, labels and original clock repairs."""
    import json

    from graphids.artifacts import link
    from graphids.cli.app import require_allocation
    from graphids.data import ctat

    require_allocation()
    if output.exists():
        raise FileExistsError(output)
    result = ctat.audit(manifest, review_root, upstream_index)
    result["script_sha256"] = link(__file__)["sha256"]
    result["implementation"] = link(ctat.__file__)
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    typer.echo(output)


@can_app.command("review-mirgu")
def review_mirgu(
    plan: Path,
    downloads: Path,
    output: Path,
    workers: Annotated[int, typer.Option(min=1, max=4)] = 4,
) -> None:
    """Review a predeclared original download cohort without scoring or approval."""
    from graphids.data.mirgu import review

    result = review(plan, downloads, output, workers)
    typer.echo(
        f"Reviewed {len(result['records'])} captures; wrote {output / 'review.json'}"
    )


@can_app.command("review-recordings")
def review_recordings(
    raw_root: Annotated[Path, typer.Option()],
    inventory: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1)] = 8,
) -> None:
    """Inspect physical recording integrity and sampled reuse leads."""
    from graphids.data.inventory import review_recordings as review

    review(raw_root, inventory, output, workers)
    typer.echo(output / "recording-review.json")


@can_app.command("review-provenance")
def review_provenance(
    plan: Annotated[Path, typer.Option()],
    readiness: Annotated[Path, typer.Option()],
    history: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Review pinned acquisition provenance without model outcomes."""
    from graphids.data.provenance import review

    review(plan, readiness, history, output, runner=Path(__file__))


@can_app.command("review-inputs")
def review_inputs(
    inventory: Annotated[Path, typer.Option()],
    cache_root: Annotated[Path, typer.Option()],
    database: Annotated[list[Path], typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Review historical file declarations without reading evaluation outcomes."""
    from graphids.data.inspection import review_inputs as review

    report = review(inventory, cache_root, database, output, runner=Path(__file__))
    typer.echo(f"Reviewed {report['evaluation_runs']} evaluation runs; wrote {output}")
