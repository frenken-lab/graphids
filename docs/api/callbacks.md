# Callbacks

Lightning owns the training loop. graphids only ships callbacks that
encode policy Lightning's stock callbacks don't:

- `Sha256ModelCheckpoint` — `lightning.pytorch.callbacks.ModelCheckpoint`
  + a `<ckpt>.sha256` sidecar. Saved-score reports verify these hashes before
  reading checkpoint metadata.

`graphids._mlflow.MLflowSystemMetricsCallback` records phase throughput and native
MLflow system metrics. `graphids._mlflow.MLflowSystemMetricsSummaryCallback`
summarizes native metric histories for offline diagnostic runs.

Lightning owns the training loop and callback lifecycle.

## `graphids.callbacks`

::: graphids.callbacks
