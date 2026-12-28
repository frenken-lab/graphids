# CLI

The current experiment surface is **validate → Lightning launch/Slurm submit → inspect**.
Config inspection expands YAML and checks the same built-in component and run
metadata as launch/submission preparation. It prints the experiment envelope
without constructing components or opening recording data. Custom class-path
constructor checks occur during execution. Launch runs one typed
`ExperimentConfig` directly with Lightning; submit wraps that launch in a
single-node sbatch script; inspect reads the run manifest and event log.
The resolved config records inputs; the run manifest records status and results.
MLflow is an export and query surface.

`gx exp results` defaults to the `graph_mamba` fit view and queries `pooled_can`
alongside historical datasets. Use `--view any --dataset hcrl_sa` for historical
test runs; repeat `--dataset` to select multiple datasets explicitly.

| Stage  | Command                  | Module                   |
|--------|--------------------------|--------------------------|
| config | `graphids exp config <yaml>`  | `config` |
| launch | `graphids exp launch <yaml>`  | `launch` |
| submit | `graphids exp submit <yaml>`  | `submit` |
| status | `graphids exp status <run>`    | `status` |
| manifest | `graphids exp manifest <run>` | `manifest` |
| results | `graphids exp results` | `results` |

There is no separate `ops` CLI surface. The run config itself carries
the stage and the stage-specific payload, so `fit` and `test` go through
`graphids.exp.run.launch_run`, and the run manifest records the exact
config that launched.

`graphids/cli/app.py` owns the root Typer app, allocation guard and command
registration. `graphids/__main__.py` invokes that app.

## `graphids.cli`

::: graphids.cli
    options:
      members: true
      show_submodules: true
