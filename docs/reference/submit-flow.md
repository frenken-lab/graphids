# Submit Flow

> Status: **current**

The live submit path is experiment-YAML based.

## Direct Lightning launch

```bash
gx exp launch configs/experiments/graph_mamba_events_source.yml
```

Flow:

1. Expand any relative base YAML and validate `ExperimentConfig`.
2. Build a `RunConfig`.
3. Call `graphids.exp.run.launch_run`.
4. The process saves configuration and records startup, executes `fit` or `test`,
   then publishes final metrics or failure in one manifest.

## SLURM Submit

```bash
gx exp submit configs/experiments/graph_mamba_events_source.yml -C ascend
```

Flow:

1. Expand any relative base YAML and validate `ExperimentConfig`.
2. Build a `RunConfig` as a submit-time validation check.
3. Render a single-node sbatch script with resource directives from `resources`.
4. Write the script to `{slurm_log_dir}/scripts/train-{experiment_name}.sbatch`
   and an expanded config snapshot named by experiment and content hash.
5. Submit it with `sbatch`.

The compute node then runs:

```bash
python -m graphids exp launch /abs/path/to/expanded-snapshot.yml
```

## Dry Run

```bash
gx exp submit configs/experiments/graph_mamba_events_source.yml -C ascend --dry-run
```

This prints the sbatch script without writing config snapshots, scripts, or
submitting jobs. The printed snapshot path is created by actual submission.

## Files Of Interest

- `graphids/cli/exp.py`
- `graphids/exp/config.py`
- `graphids/exp/run.py`
- `graphids/exp/slurm.py`
- `scripts/slurm/_preamble.sh`
- `scripts/slurm/_epilog.sh`

The old `gx run`, `gx exec --row`, `gx submit --row`, and
`gx plans submit` path is historical and should not be used for new runs.

Submission supports one node/device. `--source-root` selects a frozen checkout,
and `--dependency` supplies a Slurm dependency expression. Python callers use
`build_experiment_job`, `write_job` and `submit_script`; recipes do not modify
rendered shell text.

## Matched scheduling study

`python -m scripts.event_schedule_pair prepare OUTPUT` freezes one shared source
snapshot and two expanded YAML configs, retaining their training settings. It
checks that the arms differ only in scheduling and output identity and audits
frame coverage and per-chunk objective weights. Each arm points to the same
snapshot while retaining its own output directory.

`python -m scripts.event_schedule_pair submit OUTPUT` queues four jobs:

1. One A100 validation gate runs the tests once and smoke-checks both configs.
2. Two A100 fit jobs depend on the successful shared gate and execute Lightning.
3. One CPU job depends on both fits terminating and writes completeness and
   comparison reports, including explicit failure results.

Submission receipts are persisted after each accepted job. An interrupted
submission cannot silently resubmit accepted work. `verify OUTPUT` checks the
frozen study inputs. Preparation alone never submits training.

Gate, fits and CPU report use the same Slurm cluster so scheduler dependencies
remain valid. The report requests CPUs and memory without a GPU allocation.
Cross-cluster job dependencies are not used.
