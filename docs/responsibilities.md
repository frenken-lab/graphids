# Module responsibilities

Experiment YAML in `configs/experiments/` defines a launchable run: source data,
model, representation, resources and `fit` or `test` stage. The typed boundary
in `graphids/exp/config.py` expands inheritance, checks representation agreement,
and rejects retired contracts. `graphids/data/config.py` and
`graphids/models/config.py` define `CANEventDataConfig` and
`EventGraphMambaConfig`; `graphids/data/representation.py` defines the
`CANEventRepresentationConfig` contract. The runtime resolves the YAML types
`can_event_dm` and `event_graph_mamba` directly to their config classes.

`graphids/data/recordings.py` owns reviewed recording/provenance validation and
the shared `AssessmentRecording`/`AssessmentRoster` metadata schemas. Its
`recording_digest` binds every recording field to cache and assessment identities;
callers import it directly without loading event execution. Assessment
protocols import these schemas without importing another protocol's execution.
`graphids/data/events.py` owns lossless caches, chronological independent-stream
scheduling, and eligible target totals. `graphids/data/verify.py` owns full
canonical/cache field verification, with optional original publisher rows.
It checks identity, shapes, dtypes, physical coverage and every field using
explicit exceptions; it does not rebuild caches.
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
`graphids/exp/slurm.py` renders single-node jobs and submits
dependency-aware jobs. `graphids/cli/exp.py` exposes these operations.
`graphids/exp/provenance.py` freezes source, inventories dependency versions and
captures source identities from a working checkout or frozen runtime copy.
`graphids/callbacks.py` provides checkpoint hashes, optional task-gradient logs,
phase throughput reports and online MLflow system metrics.

The active flow is YAML → typed run → Slurm launch → Lightning `fit`/`test`
→ `.graphids/` journal and score artifacts → `gx exp ingest`.
Training uses one GPU. Snapshot reproduction lives in the verified
`archives/snapshot-2026-10-16.tar.gz` working-tree archive.

`graphids/_fs.py` owns streamed file hashing and atomic JSON publication.
`graphids/artifacts.py` owns `Artifact`, `link` and `verify_link` for hash-bound
study, review and detector files. Filesystem primitives remain independent of
Pydantic. Detector writers call `atomic_write_json` directly with
`allow_nan=False`; numerical sidecar readers stay in their domain.
Scientific commands live in `graphids/cli`: `gx comparison`, `gx can`,
`gx detector` and `gx exp`. `scripts/maintenance` contains three repository tools;
`scripts/slurm` retains the common shell job environment. Historical source
experiments, candidate-composition recipes and publication/report exporters are
archived with their original tests and dependencies.

The shared-model comparison separates experiment setup, numerical execution and
assessment:

| Module | Responsibility |
| --- | --- |
| `graphids/comparison/methods.py` | Import-safe source-method names and the separate locked assessment CLI choices |
| `graphids/comparison/study.py` | Comparison configuration, frozen studies, dependency/data identities, model construction and hash-bound checkpoint/timing loading |
| `graphids/comparison/training.py` | Source fitting, optimizer windows, checkpoint selection and bounded CUDA benchmark |
| `graphids/data/frame_features.py` | Identical causal 51-field CPU inputs for the three methods |
| `graphids/comparison/execution.py` | Shared whole-recording/prefix scoring, row-aligned score publication/validation and population metrics |
| `graphids/comparison/reporting.py` | Completed source score/metric validation, complete seed summaries, paired descriptive control differences and exact replay receipt coverage |
| `graphids/comparison/assessment.py` | Acquisition readiness, frozen thresholds, independent-normal calibration and reviewed graph execution guards |
| `graphids/comparison/uncertainty.py` | Paired acquisition bootstrap, tied weighted AP and locked assessment coverage checks |
| `graphids/comparison/audit.py` | Post-assessment input tracing, declared feature/distribution sampling, bounded prefix replay and complete audit receipt coverage |
| `graphids/data/hcrl.py` | Original HCRL T/R and DLC parsing, canonical conversion and bounded clock audit |
| `graphids/data/mirgu.py` | Direct-label CAN-MIRGU parsing, strict canonical conversion and lossless metadata-occurrence audit |

`gx comparison` exposes these operations, with input-audit stages under
`gx comparison audit`. Numerical commands require Slurm; help stays free of model
imports. Model implementations remain in `graphids/models/`. See the
[audit execution record](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-16-transfer-input-audit.md).
`graphids/data/ctat.py` owns retained upstream correspondence, clock repair and
reviewed source grouping. `graphids/data/mirgu.py` also owns reviewed ingestion,
called by `gx can review-mirgu`, without assigning acquisition approval.

`graphids/data/provenance.py` owns commit-pinned remote identities, normal-log
clock checks and verified vehicle corrections. `graphids/data/inventory.py`
inspects recording integrity/reuse leads and closes known reuse/alias/hash groups
without approving them. It owns `Components`, the shared metadata path closure
with stable minimum-path representatives; CTAT retains its reviewed overlap,
alias and source-role rules.
`graphids/data/inspection.py` owns read-only historical metric-name queries,
allowlisted data parameters and retained cache metadata. It separates exact
input declarations from path/directory preparation without claiming actual
file-level scoring. These review modules do not import model/training code.
`gx can review-provenance`, `review-inputs` and `review-recordings` expose these
review operations; their receipts retain implementation provenance.

`graphids/detection/policy.py` owns independent evidence, budgeted OR policies,
calibration and descriptive reports. `graphids/detection/profiles.py` owns scoring
from frozen statistical profiles and the shared causal payload fields.
Source-only candidate selection, profile fitting and profile export are archived
with their original tests; current detector assessment loads frozen profiles.
Live training-only timing definitions remain in
`graphids/data/context.py`. The unused adjacent-byte research scorer and
source-only diagnostic module are retained with their tests in the research
reduction archive.

`graphids/detection/io.py` owns row-aligned evidence/decision sidecars.
`graphids/detection/assessment.py` owns roster checks, normal-only calibration
and frozen streaming evaluation, exposed by `gx detector`.
`graphids/detection/parallel.py` owns versioned parallel-gap specifications,
causal timestamp state, normal-only calibration and the schema-3 zero-allowance
missing-ID branch. Earlier source candidate fitting/export scripts and the
retired Pareto, retention and attribution analyses are reproduced from the
archive. Current assessment, policy and profile contracts retain their independent
invariant tests. See the
[independent detector guide](reference/independent-detection.md).
