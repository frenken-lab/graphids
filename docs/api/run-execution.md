# Run execution

`graphids.exp.run` executes one typed `RunConfig` directly with Lightning in the
current process. Slurm allocates the node and GPU; the launcher constructs the
datamodule, model, callbacks and Trainer, then calls `fit` or `test`.

`execute_run` owns seeding, approved training-normal preparation, optional MLflow
logging and durable success/failure records. `launch_run` returns the saved run
summary. `gx exp launch CONFIG --run-dir OUTPUT` can bind an explicit output
location, allowing multiple arms to share a frozen checkout.

Lightning owns checkpoints. `Sha256ModelCheckpoint(save_last=True)` refreshes the
latest checkpoint even when its monitored score ties or regresses. Best-score
selection remains separate and every saved checkpoint has a SHA256 sidecar.
Evaluation/resume restores fitted normalizer buffers without refitting.

Training dependencies remain lazy imports. Execution supports one node/device.
Historical frozen Ray experiments retain their original source and environment;
new launches do not start Ray processes or distributed reporting callbacks.

## `graphids.exp.run`

::: graphids.exp.run
