# Callbacks

Lightning owns the training loop. graphids only ships callbacks that
encode policy Lightning's stock callbacks don't:

- `Sha256ModelCheckpoint` — `lightning.pytorch.callbacks.ModelCheckpoint`
  + a `<ckpt>.sha256` sidecar. Saved-score reports verify these hashes before
  reading checkpoint metadata.
- `ObjectiveGradientLogger` records sampled classifier/payload gradients and
  every optimizer window's losses and clipping before the update. It is opt-in
  and preserves the training RNG and parameter gradients.

`graphids.callbacks.MLflowSystemMetricsCallback` records phase throughput and native
MLflow system metrics for online runs. Phase reports are published atomically
in both offline and online runs.

Lightning owns the training loop and callback lifecycle.

## `graphids.callbacks`

::: graphids.callbacks
