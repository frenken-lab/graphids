# SLURM

The live SLURM surface is `gx exp submit <experiment.yml>`.

Implementation lives in `graphids.exp.slurm` and is exposed through
`graphids.cli.exp.submit`. It validates an `ExperimentConfig`, renders a
single-node sbatch script under the configured log directory and submits it with
`sbatch`. The script runs Lightning directly in the allocation. Preflight checks
run before training and failures propagate to the scheduler.

Source freezing and dependency inventories live in `graphids.exp.provenance`.
Study preparation imports that owner directly, without scheduler submission code.

Useful commands:

```bash
gx exp submit configs/experiments/graph_mamba_events_source.yml -C ascend
gx exp submit configs/experiments/graph_mamba_events_source.yml -C ascend --dry-run
```

## `graphids.exp.slurm`

::: graphids.exp.slurm
