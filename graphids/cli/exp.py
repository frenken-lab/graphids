"""Inspect, launch, track and query YAML-configured Lightning experiments."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from graphids.cli.app import app
from graphids.exp.config import ExperimentConfig
from graphids.exp.records import load_manifest
from graphids.exp.run import launch_run
from graphids.exp.slurm import submit_experiment
from graphids.exp.tracking import discover_runs, ingest_many, ingest_run

exp_app = typer.Typer(
    name="exp",
    help="Experiment config, launch, SLURM submission, status, and results.",
    no_args_is_help=True,
)
app.add_typer(exp_app, name="exp")
console = Console()


@exp_app.command("config")
def config(
    path: Annotated[
        Path, typer.Argument(help="YAML experiment config to validate for launch")
    ],
) -> None:
    """Validate launch settings and print the expanded experiment config."""
    experiment = ExperimentConfig.from_yaml(path)
    experiment.build_run()
    console.print_json(data=experiment.model_dump(mode="json"))


@exp_app.command("status")
def status(
    run_dir: Annotated[Path, typer.Argument(help="Run directory to inspect")],
) -> None:
    """Print manifest + latest event summary for one run."""
    from graphids.exp.records import summarize_run

    summary = summarize_run(run_dir)
    if summary is None:
        raise typer.BadParameter(f"no manifest found in {run_dir}")

    table = Table(title="run status", show_lines=False)
    table.add_column("field")
    table.add_column("value")
    table.add_row("name", summary.name)
    table.add_row("stage", summary.stage)
    table.add_row("status", summary.status)
    table.add_row("last_event", summary.last_event or "—")
    table.add_row("error", summary.error or "—")
    table.add_row("run_dir", summary.run_dir)
    table.add_row("git_sha", summary.extra.get("git_sha", "—"))
    table.add_row("run_id", summary.extra.get("run_id", "—"))
    console.print(table)


@exp_app.command("manifest")
def manifest(
    run_dir: Annotated[Path, typer.Argument(help="Run directory to inspect")],
) -> None:
    """Dump the manifest JSON for a run."""
    manifest = load_manifest(run_dir)
    if manifest is None:
        raise typer.BadParameter(f"no manifest found in {run_dir}")
    console.print_json(data=manifest.model_dump(mode="json"))


@exp_app.command("launch")
def launch(
    path: Annotated[Path, typer.Argument(help="YAML experiment config")],
    run_dir: Annotated[
        Path | None, typer.Option("--run-dir", help="Explicit output directory")
    ] = None,
) -> None:
    """Execute one experiment directly with Lightning."""
    exp_cfg = ExperimentConfig.from_yaml(path)
    run = exp_cfg.build_run(run_dir=run_dir)

    try:
        result = launch_run(run)
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(data=asdict(result))


@exp_app.command("submit")
def submit(
    path: Annotated[Path, typer.Argument(help="YAML experiment config")],
    cluster: Annotated[
        str | None, typer.Option("--cluster", "-C", help="SLURM cluster override")
    ] = None,
    partition: Annotated[
        str | None, typer.Option("--partition", "-p", help="SLURM partition override")
    ] = None,
    time_limit: Annotated[
        str | None, typer.Option("--time", "-t", help="SLURM walltime override")
    ] = None,
    gres: Annotated[
        str | None, typer.Option("--gres", help="SLURM gres override")
    ] = None,
    source_root: Annotated[
        Path | None, typer.Option("--source-root", help="Frozen source checkout")
    ] = None,
    dependency: Annotated[
        str | None, typer.Option("--dependency", help="Slurm dependency expression")
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the sbatch script without submitting"),
    ] = False,
) -> None:
    """Submit one experiment YAML as a direct Lightning SLURM job."""
    exp_cfg = ExperimentConfig.from_yaml(path)
    result = submit_experiment(
        exp_cfg,
        cluster=cluster,
        partition=partition,
        time_limit=time_limit,
        gres=gres,
        source_root=source_root,
        dependency=dependency,
        dry_run=dry_run,
    )
    if dry_run:
        typer.echo(result.script, nl=False)
        return
    console.print_json(
        data={
            "job_id": result.job_id,
            "script_path": str(result.script_path),
            "command": list(result.command),
            "stdout": result.stdout.strip(),
        }
    )


@exp_app.command("results")
def results(
    view: Annotated[
        str,
        typer.Option("--view", "-v", help="Result view in configs/result_views.yml"),
    ] = "graph_mamba",
    dataset: Annotated[
        list[str] | None,
        typer.Option(
            "--dataset", "-d", help="Dataset to query; repeat for multiple datasets"
        ),
    ] = None,
    variant: Annotated[
        list[str] | None,
        typer.Option(
            "--variant", help="Variant to include; repeat for multiple variants"
        ),
    ] = None,
    all_runs: Annotated[
        bool,
        typer.Option("--all", help="Show all matching runs, not latest per variant"),
    ] = False,
    tracking_uri: Annotated[
        str | None, typer.Option("--tracking-uri", help="Override MLflow tracking URI")
    ] = None,
    output_format: Annotated[
        str, typer.Option("--format", help="table or json")
    ] = "table",
) -> None:
    """Query configured MLflow result views."""
    from graphids.exp.results import query_result_view

    if tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
    datasets = dataset or [
        "pooled_can",
        "hcrl_sa",
        "set_01",
        "set_02",
        "set_03",
        "set_04",
    ]
    rows = sorted(
        query_result_view(
            view=view,
            datasets=datasets,
            variants=variant,
            latest=not all_runs,
        ),
        key=lambda row: (row.dataset, row.variant, row.start_time or 0),
    )
    if output_format == "json":
        console.print_json(data=[row.flat() for row in rows])
        return
    if output_format != "table":
        raise typer.BadParameter("--format must be table or json")

    table = Table(title=f"{view} results", show_lines=False)
    base_cols = ["dataset", "variant", "status", "run_id"]
    metric_cols = list(rows[0].metrics) if rows else []
    for col in [*base_cols, *metric_cols]:
        table.add_column(col)
    for row in rows:
        payload = row.flat()
        values = []
        for col in [*base_cols, *metric_cols]:
            value = payload.get(col)
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            elif value is None:
                values.append("n/a")
            else:
                values.append(str(value))
        table.add_row(*values)
    console.print(table)


@exp_app.command("ingest")
def ingest(
    run_dir: Annotated[Path, typer.Argument(help="Directory with saved run records")],
    tracking_uri: Annotated[
        str | None, typer.Option("--tracking-uri", help="Override MLflow tracking URI")
    ] = None,
    no_artifacts: Annotated[
        bool, typer.Option("--no-artifacts", help="Skip artifact upload/copy")
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Create a new MLflow run even if this run_dir was ingested"
        ),
    ] = False,
) -> None:
    """Serialize one offline GraphIDS run into MLflow."""
    result = ingest_run(
        run_dir,
        tracking_uri=tracking_uri,
        log_artifacts=not no_artifacts,
        skip_existing=not force,
    )
    console.print_json(data=asdict(result))


@exp_app.command("ingest-root")
def ingest_root(
    root: Annotated[
        Path, typer.Argument(help="Directory tree containing GraphIDS run directories")
    ],
    tracking_uri: Annotated[
        str | None, typer.Option("--tracking-uri", help="Override MLflow tracking URI")
    ] = None,
    no_artifacts: Annotated[
        bool, typer.Option("--no-artifacts", help="Skip artifact upload/copy")
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Create new MLflow runs even if run_dirs were ingested"
        ),
    ] = False,
) -> None:
    """Serialize all offline GraphIDS runs below a root into MLflow."""
    runs = discover_runs(root)
    results = ingest_many(
        runs,
        tracking_uri=tracking_uri,
        log_artifacts=not no_artifacts,
        skip_existing=not force,
    )
    console.print_json(data=[asdict(result) for result in results])
