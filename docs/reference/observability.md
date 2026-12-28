# Observability & Logging

> Status: **current**

GraphIDS has three observability surfaces:

- Per-run saved configuration, authoritative manifest and lifecycle events.
- MLflow SQLite for post-run params, tags, metrics, and artifacts.
- SLURM stdout/stderr logs for process text.

## Run Directory

```text
{run_root}/{dataset}/{experiment_name}/{run_name}/
  resolved-run.yml
  .graphids/
    manifest.json
    events.jsonl
  checkpoints/
  artifacts/
```

`gx exp status <run_dir>` reads `.graphids/manifest.json` and
`.graphids/events.jsonl`.

## MLflow

By default:

```text
GRAPHIDS_MLFLOW_MODE=offline
```

Training and evaluation jobs do not write to the shared MLflow SQLite database
while running. Schema-2 manifests hold final status, metrics and failures; a
separate serialized step derives an MLflow export from that manifest and
`resolved-run.yml`. Historical `mlflow_ingest.json` files remain supported:

```bash
gx exp ingest <run_dir>
gx exp ingest-root <root>
```

For controlled debugging, `GRAPHIDS_MLFLOW_MODE=online` restores the live
Lightning `MLFlowLogger`. In either path, the default MLflow tracking URI is:

```text
sqlite:///$GRAPHIDS_LAKE_ROOT/mlflow.db
```

`GRAPHIDS_MLFLOW_MODE=disabled` (also `off` or `none`) keeps results local.
The saved manifest records this choice; batch ingestion skips those runs.

Experiment names are created as:

```text
graphids/{dataset}/{stage}
```

Run names are `RunConfig.name`, normally the experiment name.

### Tags

`graphids.exp.tracking.mlflow_tags(run)` writes:

```text
graphids.stage
graphids.phase
graphids.group
graphids.variant
graphids.run_dir
graphids.git_sha
graphids.dataset
graphids.seed
graphids.plan_id
graphids.representation
```

### Params

`graphids.exp.tracking.mlflow_hparams(run)` writes:

```text
graphids.stage
graphids.dataset
graphids.seed
graphids.plan_id
graphids.git_sha
graphids.run_dir
graphids.representation
graphids.representation_cfg/*
graphids.payload/*
graphids.resource.<field>
```

Nested payload fields are flattened by `gx exp ingest`.

### Metrics

The event model logs separately normalized classification and normal-only payload
losses, plus exact frame metrics such as `val/classification_frame_ap`.
`graphids.exp.run` captures scalar `trainer.callback_metrics` after
`fit` and `test` into the authoritative manifest; vector metrics are omitted.

`graphids.callbacks.MLflowSystemMetricsCallback` records phase throughput under
`.graphids/phase_metrics.json` using atomic JSON publication. When a live MLflow
run is available it also starts MLflow's native system metrics monitor.
Phase bookkeeping accumulates detached integer event counts and float64 time
sums on each batch device. It transfers totals once at phase end before recording
elapsed wall time. The scored mask determines event counts independently of
label availability; exceptions discard unfinished counters.

## SLURM Logs

`graphids.paths.slurm_log_dir()` resolves the configured log root. Submitted
experiment jobs write:

```text
{slurm_log_dir}/
  scripts/train-{experiment_name}.sbatch
  scripts/{experiment_name}-{config_hash}.yml
  train-{experiment_name}_{job_id}.out
  train-{experiment_name}_{job_id}.err
```

Examples:

```bash
tail -n 80 "$GRAPHIDS_SLURM_LOG_DIR/train-${experiment_name}_${job_id}.err"
sacct -j "$job_id" --format=JobID,JobName%36,State,ExitCode,Elapsed -P
squeue -j "$job_id" -o '%i %j %T %M %R'
```

## Querying MLflow

The default command uses the `graph_mamba` fit view and queries `pooled_can`
alongside the historical `hcrl_sa` and `set_01` through `set_04` datasets:

```bash
gx exp results
gx exp results --view graph_mamba --dataset pooled_can
```

An explicit `--dataset` replaces that list; repeat it to select several datasets.
The `any` view retains its historical test-run filter and metric-name fallbacks:

```bash
gx exp results --view any --dataset hcrl_sa
```

Comparison studies publish their own `report.json` artifacts.

```python
from graphids.exp.tracking import configure_tracking_uri
from mlflow.tracking import MlflowClient

configure_tracking_uri()
client = MlflowClient()
experiments = client.search_experiments(filter_string="name LIKE 'graphids/%'")
exp_ids = [e.experiment_id for e in experiments]

runs = client.search_runs(
    exp_ids,
    filter_string="tags.graphids.plan_id = 'graph_mamba_events_source_seed42'",
)

for run in runs:
    print(run.info.run_id, run.data.metrics)
```

## MLflow UI

```bash
source .env
mlflow ui --backend-store-uri "sqlite:///$GRAPHIDS_LAKE_ROOT/mlflow.db" --port 5000
```
