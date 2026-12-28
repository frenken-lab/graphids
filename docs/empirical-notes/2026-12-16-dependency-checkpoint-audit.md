# Dependency and checkpoint requirements — December 16, 2026

This follows consolidation commit `b424936`. The checkout was clean before the
audit. No numerical code, model configuration, tests or historical evidence was
changed. **Pytest, numerical parity and the transfer-input audit remain unrun.**

Execution records and the metadata inventory are retained outside Git:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/dependency-checkpoint-audit-20261216T211948Z/
```

## Allocation access and prepared validation

`preflight.json` records fresh association queries, an empty queue and a
`sbatch --test-only --account=pas1266` check of the prepared validation job.
Both association queries returned no `rf15` entries, including the explicit
`pitzer,ascend,cardinal` query. Submission checking failed with
`Invalid account or account/partition combination specified`. No job was
submitted. Restoring the user's association requires an authorized account or
an administrator; Unix project-group membership does not establish Slurm access.

Before editing, the original runtime checker verified all **416** frozen files
against the live checkout, and the evidence checker verified all **121** historical
artifact hashes. The original research-reduction execution directory is unchanged.

The pending validation is also prepared in `baseline-validation/validate.sbatch`,
using the isolated `baseline-checkout/` Git worktree at `b424936`. Only checkout
and output locations differ from the original job. Test commands, numerical parity
assertions and the earlier numerical baseline are preserved. The copied runtime
checker passes against all 416 original frozen files. This lets validation run
after current documentation/dependency edits without weakening the original
runtime identity check or rewriting its manifest.

After access is restored, submit this baseline job with the authorized account.
Continue the original staged source/input/replay audit only after its predecessor
jobs succeed, as specified in the [transfer-input execution record](2026-12-16-transfer-input-audit.md).
No further numerical simplification should precede these results. A subsequent
environment sync needs its own allocation and isolated environment: frozen
runtime copies share the existing `.venv`, which this audit did not modify.

## Dependency changes

The review combined current Python import ASTs, repository searches, required and
optional lockfile edges, and installed distribution requirements. It did not rely
on missing direct imports alone. `dependencies.json` records the findings.

- Remove runtime declaration `polars` and development declaration `httpx`.
  Neither has a current source, script, test or configuration consumer. In the
  previous lock their only incoming edges were GraphIDS declarations. Installed
  scikit-learn requirements for Polars belong to its documentation/test extras;
  FastAPI, Starlette, Databricks and Hugging Face HTTPX requirements likewise
  belong to extras GraphIDS does not request.
- `uv lock --offline` removes `polars`, `polars-runtime-32`, `httpx` and
  `httpcore`. Every remaining non-GraphIDS package record is identical, including
  versions, source identities, hashes and dependency edges. `h11` remains required
  by Uvicorn; AnyIO remains required by Starlette. No packages were uninstalled.
- Review telemetry separately and retain `psutil` and `nvidia-ml-py`.
  `MLflowSystemMetricsCallback` starts MLflow's monitor. The installed
  `mlflow-skinny` CPU/disk/network monitors import `psutil`; its GPU monitor
  imports `pynvml`, supplied by `nvidia-ml-py`. These runtime capabilities are not
  declared as required edges by the skinny distribution. Their absence could
  disable telemetry despite the absence of direct GraphIDS imports.
- Retain MLflow for tracking, results and ingestion, and Structlog for CLI
  logging. Retain the existing TorchMetrics and Filelock declarations: Lightning
  requires TorchMetrics, while Torch and the pinned Hugging Face stack require
  Filelock. This pass does not change their version floors.

The installed editable GraphIDS metadata reports version `1.0.0`, while the
current project declares `2.0.0`. Installed metadata was supporting evidence;
the project and lockfile define the current recipe. The shared environment was
left unchanged for frozen-runtime reproducibility.

## Checkpoint requirements

`checkpoint-inventory.json` inventories **810 checkpoint/model paths**, **101**
event-model resolved YAML sidecars and three detector systems. These counts include
synthetic smoke/validation artifacts and are not counts of independent models or
scientific evidence. All **18** distinct checkpoint paths declared in tracked
documentation/configuration/evidence exist. The walk excludes caches, score and
artifact directories, frozen source/runtime directories and symlinks; files
outside this execution root are not exhaustively inventoried. No tensor or pickle
was deserialized, and checkpoint content hashes were not reverified here.

| Contract | Retained requirement |
| --- | --- |
| Comparison models | `comparison/study.build_neural` reconstructs schema-2 classifier-only GraphIDS, with optional graph ablation, from the frozen study recipe and saved timing profile. Its `best.pt` contains selected weights and source identity; it is distinct from a Lightning resume checkpoint. `latest.pt` stores weights/optimizer/epoch but lacks the Lightning RNG/input contract and does not establish exact resume. |
| Full execution and payload objectives | Historical classifier checkpoints can use full execution even with payload weight zero; cross-mode loading is rejected. The schema-1 detector system retains hash-bound joint and independent payload checkpoints/configurations. Its selected policy is statistical `gap`, so those neural controls are retained references rather than selected neural branches. The live assessment loader still requires full execution and positive payload weight when a neural specialist is selected. Removing the payload head or objective needs a separate reproduction/compatibility decision. |
| EMA | Two resolved EMA smoke-run configurations declare decay `0.999`, each with four saved checkpoint paths. This is no full-fit benefit claim. Loading requires live parameters plus the separate shadow parameters, decay and update count; the latter must equal saved optimizer steps. Live/EMA states and score retention remain independent. |
| Model schema versions | Sidecars explicitly declare schema 2 in 80 cases and schema 3 in two; 19 omit the field and cannot be assigned a historical schema from today's default. A vehicle-timing schema-3 run retains two checkpoint paths. Current schema 1 omits same-ID fields, schema 2 adds them, and schema 3 binds vehicle timing tables/vocabulary. Model and representation schema numbers are separate contracts. |
| Detector schema versions | Retained systems exist for versions 1, 2 and 3. Parallel-gap schema 2 and additive schema 3 retain different calibration/allocation semantics; they cannot be collapsed by renumbering or applying the same zero-allocation rule. |
| Exact Lightning resume | Preserve epoch-boundary coverage, source-manifest identity, validated model configuration, execution mode, data/schedule identity, fitted timing buffers, optimizer state and Python/NumPy/Torch/CUDA RNG. Vehicle timing additionally binds vocabulary identity. Existing independent resume, causality, gradient and coverage tests remain intact. |

These metadata findings support retaining auxiliary payload training, EMA and
older supported schemas for now. They do not certify loading or numerical
equivalence. Any proposed retirement must identify the affected retained
checkpoints and matching archived runtime, then verify inference and any promised
resume behavior inside an allocation. Missing historical schema fields require
checkpoint/snapshot inspection, not inference from current defaults.

## Verification and limits

Offline lock consistency, exact retained-package comparison, Ruff,
documentation lint and whitespace checks pass. Production/library, script, test
and configuration files remain byte-identical to `b424936`; only dependency
metadata and current documentation change. Historical evidence and frozen runtimes
remain unchanged. No cross-commit recipe comparison treats an automatically
injected `git_sha` as a scientific setting change; preset files did not change in
this pass.

Runtime testing remains blocked by Slurm access. The inventory and static checks
are not numerical evidence or an explanation of frozen-transfer performance.

The subsequent [static consolidation review](2026-12-16-static-consolidation.md)
traces Structlog beyond its direct import and finds no current emitters; it
removes that setup/dependency and records limited source/test plumbing changes.
The owner has deferred compute work because the allocation budget is exhausted.
