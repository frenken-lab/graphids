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
and Lightning evaluation hooks. `graphids/evaluation.py` owns packed frame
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
`scripts/event_report.py` shares finished-pilot/source identity checks and report
bundle publication across the source diagnostics. Individual analysis scripts
own their numerical calculations and report-specific provenance.
`scripts/event_schedule_pair.py` freezes, audits and submits the matched
recording/interleaved pair and reports source metrics, gradient observations
and initialization/coverage checks without automatic model promotion.

`graphids/detection.py` owns independent evidence, budgeted OR policies and
development selection. `graphids/detection_profiles.py` owns frozen statistical
controls; historical scripts delegate to the same calculations.
`graphids/detection_io.py` owns row-aligned evidence/decision sidecars and artifact
identities. `graphids/detection_assessment.py` owns assessment roster checks,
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
