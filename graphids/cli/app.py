"""Typer app and command registration, without model/training imports."""

from __future__ import annotations

import logging
import os
from typing import Annotated

import typer

app = typer.Typer(
    name="graphids",
    help="GraphIDS: CAN intrusion detection with shared graph-Mamba models",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


@app.callback()
def _main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Debug logging")
    ] = False,
) -> None:
    """Shared setup for every subcommand."""
    logging.getLogger("graphids").setLevel(logging.DEBUG if verbose else logging.INFO)


def require_allocation() -> None:
    """Keep scientific work in a scheduler allocation; help stays import-safe."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise typer.BadParameter("run this command inside a Slurm allocation")


# Register the shared command surface without importing model execution.
import graphids.cli.can  # noqa: E402,F401
import graphids.cli.comparison  # noqa: E402,F401
import graphids.cli.detection  # noqa: E402,F401
import graphids.cli.exp  # noqa: E402,F401
