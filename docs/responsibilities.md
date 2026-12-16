# Module responsibilities

Experiment YAML in `configs/experiments/` defines a launchable run: source data,
model, representation, resources and `fit` or `test` stage. The typed boundary
in `graphids/exp/config.py` expands inheritance, checks representation agreement,
and rejects retired contracts. `graphids/data/config.py` and
`graphids/models/config.py` define `CANEventDataConfig` and
`EventGraphMambaConfig`; `graphids/data/representation.py` defines the
`CANEventRepresentationConfig` contract. The runtime resolves the YAML types
`can_event_dm` and `event_graph_mamba` directly to their config classes.

`graphids/data/recordings.py` owns reviewed recording/provenance validation.
`graphids/data/events.py` owns lossless caches, chronological independent-stream
scheduling, and eligible target totals. `graphids/data/verify.py` owns source
ingestion verification.
`graphids/models/event_graph_mamba.py` owns continuous learned state,
truncated backpropagation, separately normalized objectives, epoch checkpoints,
and Lightning evaluation hooks. Read `fields` → `scan`/`_execute` →
`_readout_batched` → `training_step` to follow the scientific path. Packed input
fields and named readout indices keep tensor shapes and history access explicit;
`EventGraphMambaState` carries one recording's caches and ID memory.
`graphids/evaluation.py` owns packed frame
scores, recording coverage checks and the evaluation index; it uses only NumPy
and the standard library. Shared exact AP and AUC live in `graphids/metrics.py`, using one
tied-score ranking pass.

`graphids/exp/run.py` constructs components and executes a validated run through
Lightning directly. `graphids/exp/records.py` owns saved configuration, authoritative
status/results and lifecycle events. `graphids/exp/tracking.py` configures MLflow,
constructs online loggers, derives exports from those records and reads historical
offline payloads.
`graphids/exp/slurm.py` renders single-node jobs, freezes source and submits
dependency-aware jobs. `graphids/cli/exp.py` exposes these operations.
`graphids/callbacks.py` provides checkpoint hashes, optional task-gradient logs,
phase throughput reports and online MLflow system metrics.

The active flow is YAML → typed run → Slurm launch → Lightning `fit`/`test`
→ `.graphids/` journal and score artifacts → `gx exp ingest`.
Training uses one GPU. Snapshot reproduction lives in the verified
`archives/snapshot-2026-10-16.tar.gz` working-tree archive.

`graphids/_fs.py` owns streamed file hashing and atomic JSON publication.
`graphids/artifacts.py` owns `Artifact`, `link` and `verify_link` for hash-bound
study, review and detector files. Numerical sidecar readers stay in their domain.
`scripts/event_report.py` shares finished-pilot/source identity checks and report
bundle publication across the source diagnostics. Individual analysis scripts
own their numerical calculations and report-specific provenance.
`scripts/event_schedule_pair.py` freezes, audits and submits the matched
recording/interleaved pair and reports source metrics, gradient observations
and initialization/coverage checks without automatic model promotion.

The shared-model comparison separates experiment setup, numerical execution and
assessment:

| Module | Responsibility |
| --- | --- |
| `graphids/exp/comparison.py` | Comparison configuration, frozen studies, dependency/data identities and model construction |
| `graphids/exp/comparison_training.py` | Source fitting, optimizer windows, checkpoint selection and bounded CUDA benchmark |
| `graphids/data/frame_features.py` | Identical causal 51-field CPU inputs for the three methods |
| `graphids/comparison.py` | Shared causal chunk execution, row-aligned score publication and population metrics |
| `graphids/comparison_reporting.py` | Completed source score/metric validation, complete seed summaries, paired descriptive control differences and exact replay receipt coverage |
| `graphids/comparison_assessment.py` | Acquisition readiness, frozen thresholds, independent-normal calibration and reviewed graph execution guards |
| `graphids/comparison_uncertainty.py` | Paired acquisition bootstrap, tied weighted AP and locked assessment coverage checks |
| `graphids/data/hcrl.py` | Original HCRL T/R and DLC parsing, canonical conversion and bounded clock audit |
| `graphids/data/mirgu.py` | Direct-label CAN-MIRGU parsing, strict canonical conversion and lossless metadata-occurrence audit |

`scripts/shared_vehicle_comparison.py` only parses and dispatches the existing
commands. Model implementations remain in `graphids/models/`.
`scripts/can_mirgu_review.py` reviews the complete predeclared download cohort,
publishes canonical identities and reports temporal/whole-sequence links without
approving acquisitions, assigning trusted roles or importing model code.

`graphids/data/provenance.py` owns commit-pinned remote identities, normal-log
clock checks and verified vehicle corrections. `graphids/data/inventory.py`
closes known reuse/alias/hash groups without approving them.
`graphids/data/inspection.py` owns read-only historical metric-name queries,
allowlisted data parameters and retained cache metadata. It separates exact
input declarations from path/directory preparation without claiming actual
file-level scoring. These review modules do not import model/training code.
`scripts/event_evaluation_review.py` and `scripts/event_transfer_review.py` are
CLI entry points; their reports bind the entry point and library implementation.

`graphids/detection.py` owns independent evidence, budgeted OR policies and
development selection. `graphids/detection_profiles.py` owns frozen statistical
controls; historical scripts delegate to the same calculations.
`graphids/detection_io.py` owns row-aligned evidence/decision sidecars.
`graphids/detection_assessment.py` owns assessment roster checks,
normal-only calibration and frozen streaming evaluation outside the training
datamodule. `graphids/detection_diagnostics.py` owns frozen-candidate Pareto
frontiers, family/recording TP-retention comparisons and retrospective error
attribution. `scripts/event_detection_retention.py` joins hash-bound source and
refinement summaries, verifies matching cohorts and publishes retention
sensitivity analyses. `scripts/event_detection_diagnostics.py`
verifies saved-source inputs and publishes those diagnostics without promoting a
policy. `scripts/event_detection_refinement.py` owns the fixed source experiment
for missing-ID timing support and early-gap byte corroboration. Timing fits stay
in `graphids/data/context.py` and profiles in `graphids/detection_profiles.py`;
the historical fitting path is preserved. See the
[independent detector guide](reference/independent-detection.md).

`graphids/detection_parallel.py` owns the versioned parallel-gap specification,
profile-extension validation, causal timestamp state and normal-only branch
calibration. Its schema-3 additive contract binds an allocated base detector and
a separately calibrated zero-allowance missing-ID branch. `scripts/event_detection_bundle.py` replays source evidence and
bounded classifier prefixes before exporting a research candidate. Assessment
consumes this same scorer; export is separate from policy promotion.

`scripts/event_detection_additive.py` owns the fixed source replay that preserves
the original selected policy and adds the frozen missing-ID gap branch. It checks
streaming evidence, frame-level alert retention and unchanged normal FP, then
publishes source diagnostics and decisions without fitting or system export.

`graphids/detection_context.py` owns frozen adjacent-byte counts and hierarchical
backoff to temporal byte probabilities. `scripts/event_detection_context.py`
fits the one source-only context hypothesis on the archived normal-training
cohort, compares its zero-added-normal-FP composition with a temporal control,
and publishes evidence, coverage and error attribution without selection or
assessment-system changes.
