# CLI

The current experiment surface is **validate → Lightning launch/Slurm submit → inspect**.
Validation is pure YAML/Pydantic checking; launch runs one typed
`ExperimentConfig` directly with Lightning; submit wraps that launch in a
single-node sbatch script; inspect reads the run manifest and event log.
The resolved config records inputs; the run manifest records status and results.
MLflow is an export and query surface.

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

`app.py` owns the root Typer app + shared option types.
`__main__.py` imports each submodule to register commands.

## `graphids.cli`

::: graphids.cli
    options:
      members: true
      show_submodules: true
