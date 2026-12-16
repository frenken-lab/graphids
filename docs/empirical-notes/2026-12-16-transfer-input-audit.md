# Transfer-input audit and consolidation — December 16, 2026

The owner authorized the consolidation and frozen-transfer input audit. Code and
regression cases are implemented; **the new test suite and numerical/data audit
have not run**. The first source-upstream job submission failed with
`Invalid account or account/partition combination specified`. Scheduler queries
returned no association for `rf15`; `pas1266` listed another user. A default-account
test submission also failed because an account must be specified. This is an
allocation-access blocker, not a model or dataset finding.

Initial execution directory, retaining the rejected submission:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/transfer-input-audit-20261216T154829Z/
```

Package-consolidation runtime, preserved before the follow-up simplification:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/package-consolidation-20261216T160836Z/
```

Domain-simplification runtime, preserved before script cleanup:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/domain-simplification-20261216T161520Z/
```

First script-cleanup runtime, preserved before CLI/test consolidation:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/script-cleanup-20261216T180922Z/
```

CLI/invariant runtime, preserved before the next research reduction:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/invariant-consolidation-20261216T182417Z/
```

Current reduction runtime and prepared jobs:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/research-reduction-20261216T203615Z/
```

`baseline.json` retains the starting Git identity and all historical evidence
manifests. `source-upstream-submission.json` retains the rejected submission.
`historical-evidence.json` verifies all **121** checked-in evidence artifact
hashes unchanged. No raw data, cache, score, checkpoint, threshold, assessment
roster or original receipt was rewritten. ROAD remains outside this work.

## Consolidation

- Fourteen modules are grouped into `graphids/comparison/` and
  `graphids/detection/`, reducing the package root from 22 Python files to 10.
  Comparison study setup and training now live with comparison execution and
  assessment. Package initializers remain empty of re-exports; callers import
  the owning module. Shared metrics, artifacts, evaluation and callbacks remain
  at the root. Historical frozen implementations remain unchanged.
- `graphids/exp/provenance.py` owns the existing working-checkout/frozen-runtime
  source identity function. Active reports and tests import it directly.
- Diagnostic consumers import payload calculations from
  `graphids/detection/profiles.py`, avoiding the historical script re-export.
  The unused compatibility re-export was removed during script cleanup.
- `graphids/data/verify.py` retains successful receipt fields and checks every
  physical field in bounded blocks. Explicit exceptions replace assertions;
  shape/dtype, recording metadata, digest, file hash, padding and exact stream
  coverage checks are enforced. Optional publisher rows are compared without
  overriding their labels. Verification opens existing caches without rebuilding.
- `graphids/comparison/audit.py` owns audit preparation, input tracing, sampled
  distribution/feature checks, bounded prefix replay and complete receipt
  aggregation. `scripts/comparison/audit.py` only parses and dispatches.
- NumPy and Torch feature construction remain independent. No model arithmetic,
  feature definition, timing fit, training loop or assessment protocol changes.

## Audit boundaries and acceptance

The planned population is all **21** source query recordings from the original
December 11 CTAT study and all **37** recordings in the completed frozen
CAN-MIRGU assessment. Later source repeats and CTAT + HCRL fits do not replace
these checkpoints. The three models, timing profiles and source thresholds are
bound by `configs/experiments/shared_transfer_assessment_v1.json`.

1. Re-run the existing CTAT upstream correspondence/clock-repair audit against
   the locked source manifest and retained pinned downloads. Clock repairs are
   reproduced in temporary scratch, with original identities unchanged.
2. Compare every canonical row against existing cache timestamps, numeric IDs,
   payload lengths, bytes, zero padding and labels. Additionally compare every
   original CAN-MIRGU publisher row using integer-microsecond parsing and direct
   publisher labels. All streams must end at exactly the declared frame count.
3. Compare NumPy/Torch 51-field inputs over deterministic spans at recording
   start, the original chunk boundary, midpoint and recording end. Acceptance
   remains `atol=2e-7, rtol=1e-6`, matching the existing feature parity test.
   CPU field construction uses the reference backend without a Mamba scan;
   CUDA field checks run with the original checkpoint during replay.
4. Describe elapsed time, bus/same-ID gaps, normalized timing, absent fitted IDs,
   fallback/clipping and payload lengths using at most 65,536 equally spaced
   physical rows per recording, including endpoints. Predecessors come from
   the full recording. These are sampled per-recording descriptions, not pooled
   population quantiles or estimates of independent driving exposure.
5. Replay at most two original chunks from the true reset boundary of every
   scored source-selection and target recording. Histograms run on CPU; original
   neural checkpoints run on CUDA. Require exact saved float32 probabilities
   and source-threshold decisions. Verify histogram class order `[0, 1]` and
   retain original positive-logit sigmoid semantics. Carry neural state across
   the chunk boundary and reset between recordings. Apply only the original
   declared target graph rejection-guard amendment.
6. Publish a successful summary only with complete input and three-method prefix
   coverage from one hash-bound audit plan. Failed, partial or mismatched receipts
   cannot certify completion. Bounded replay does not certify all-frame replay.

All commands require a Slurm allocation. Audit output paths must be new; retries
retain their original failure receipts and use separate paths.

## Follow-up package code audit

The owner requested an audit of the grouped modules for repetition and clarity.
The following shared operations now have one owner:

- `comparison/study.load_model` reads hash-bound weights and the saved timing
  profile for both assessment and audit replay. It never refits timing.
- `comparison/execution.score_recording` scores complete recordings or bounded
  prefixes. Audit replay no longer carries a second inference/chunk loop.
- `comparison/execution.load_scores` owns saved comparison-score identity,
  hash, finite-value, float32 and coverage checks for reporting, uncertainty and
  audit. Paired analysis now explicitly enforces the same float32 contract as
  source reporting. Audit additionally retains its probability-range check.
- `population_metrics` computes ranking and thresholded counts together for
  each recording, removing the repeated AP/AUC sort.
- `detection/profiles.payload_fields` owns preceding same-ID bytes, missing-byte
  sentinels, byte positions and validity for the temporal and context scorers.
  Both fitters use its shared trusted normal-payload training iterator.
- `data/recordings` owns the unchanged reviewed-roster schemas. Comparison no
  longer imports detector assessment execution merely to parse roster metadata.
- The unreferenced `source_recording_rows` wrapper is removed.

Detector-policy fitting, schema-2/schema-3 calibration, weighted acquisition AP,
normalization and predictive backoff formulas retain their existing definitions.
Different calibration populations and the independent numerical oracles remain
separate. No generic execution framework or package-level facade is introduced.

`static-review.json` records definition-level changes and verifies that the moved
roster schemas have identical ASTs. Numerical before/after parity and expanded
prefix/score-corruption regression cases are prepared for the CPU allocation;
they have not executed. Simplification is not evidence about the transfer cause.

## Script cleanup, first pass

The owner requested cleanup of the flat scripts directory. Its 34 command-line
tools now live in `comparison`, `data`, `detection`, `studies`, `reports` and
`maintenance`, with a task catalog in `scripts/README.md`. The shared shell job
environment remains in `scripts/slurm`. Older source-development commands retain
test/workflow consumers and remain available for reproduction.

`graphids/exp/reporting.py` now owns the shared pilot checks and report bundle
writer. `graphids/exp/source_data.py` owns the existing `checkpoint_manifest` and
`source_caches` functions, removing detector experiments' dependency on the
repeat-report command for input loading. The unused payload-control compatibility
re-export is deleted. Four detector commands defer their event-data container
import until report execution, so help does not import Torch through that path.

Current imports, test paths, monkeypatch targets, generated job commands,
pre-commit configuration, cluster inventory tool attribution and maintained
guides use the new paths. Prior dated notes, evidence manifests and frozen
sources retain their original paths. Validation/audit job templates are refreshed
in the new execution directory; earlier prepared runtimes remain preserved.

`script-layout-before.json` and `script-path-map.json` record the original source
hashes and moves. `script-layout-review.json` verifies all 140 moved function/class
definitions retain their ASTs after the explicit import/command/root-path
migration. This is a static check; scientific regression and parity execution
remain pending allocation access.
All 33 commands with argparse help passed fresh-process `--help` checks;
the remaining command, documentation lint, passed its direct execution.
Local script/library imports resolve statically. Ruff and shell syntax checks
pass. The refreshed runtime contains 473 source/configuration/documentation files.

## CLI consolidation and invariant tests

The owner found the first pass still retained too many CLI scripts and requested
tests centered on invariants. The current interface is the existing `gx` CLI:
`comparison` (including nested input `audit`), `can`, `detector` and `exp`.
Comparison source status and complete-summary publication share `report`, with
`--output` selecting summary publication. Only three repository maintenance
scripts remain, down from 34 standalone command scripts.

Older source-study, candidate-composition/export and report launchers are retired.
The exact pre-retirement source, tests, configuration and lockfile are retained in
`source-workflows-before.tar.gz`; the versioned
`archives/source-workflows-2026-12-16.json` records its absolute location and
SHA256. Its 473 frozen source-file hashes were verified. Earlier runtimes,
measured evidence, original manifests, scores and checkpoints are unchanged.

Retained CTAT upstream correspondence/clock logic lives in `data/ctat`; reviewed
MIRGU ingestion joins `data/mirgu`, recording/reuse inspection joins `data/inventory`,
and lossless score packing joins `evaluation`. Report-only experiment-library
helpers introduced in the first cleanup are retired with their consumers.
`invariant-review.json` checks 14 moved definitions, including the shared timing
test fixture, for identical ASTs after import/path changes. It checks local import
resolution and records the surviving test edits explicitly.

Tests now contain **217 defined test functions in 47 modules**, versus 271 in 59
before this pass. These are source-definition counts, not executed/collected
pytest results. Report/preset assertions and tests specific to retired workflows
are removed. Independent control, inventory and source-group invariants move to
their library-focused tests; shared fixtures replace imports from test modules.
The retained source-schedule and score-retention tests drop their old report
assertions while retaining independent outputs, gradients, weights, optimizer,
RNG and score comparisons. The frozen-source immutability invariant now tests
the live snapshot API directly, including dirty, untracked and deleted files.
`tests/README.md` maps the retained scientific/workflow invariants to their owners.

Scientific arithmetic and independent numerical oracles remain unchanged by this
pass. Runtime regression, numerical parity and the real data audit remain pending
allocation access; static CLI checks do not certify those results. Prepared job
templates use `python -m graphids` and retain the earlier numerical parity baseline.

## Authorized research reduction, items 1–3

The owner authorized archiving the unused detector research modules, reducing
preset inheritance and removing helpers that only had test callers. The
pre-reduction runtime is retained as `before-source.tar.gz`; its SHA256 and
retired-file inventory are in `archives/research-reduction-2026-12-16.json`.
Earlier runtime copies and measured artifacts remain unchanged.

- `detection/diagnostics.py` and `detection/context.py`, totaling 627 implementation
  lines, are archived with their four research-specific test modules. No active
  CLI or numerical execution imports them.
- Nine historical scheduling, payload-objective and joint graph-control YAML
  presets are archived. The source base, classifier core, optional EMA and
  optional vehicle-timing presets remain. The core now extends the source base
  directly, reducing its recipe from six files to two.
- `preset-parity.json` compares every retained expanded dictionary and validated
  `ExperimentConfig` dictionary against its pre-edit version. All four are
  identical, including model/data settings, optimizer, callbacks, epoch counts,
  resource declarations and placeholder strings. This check constructs no model
  and accesses no recordings.
- The unused `prediction_storage_bytes`, `check_groups` and
  `raw_average_precision` helpers are removed. Existing metric tests retain
  independent precision-threshold and pairwise-AUC oracles. Packed-score AP now
  uses literal fixture endpoints (29/36 classification; 5/6 supported payload).
  The live source-group test now includes an unselected intermediate when
  checking transitive reuse and train/validation separation.
- Storage-estimator assertions are removed from EMA/config tests. Live EMA,
  checkpoint, retention and optimizer/RNG invariants remain. The suite now has
  201 defined test functions in 43 modules, versus 217 in 47 before this pass;
  these are source counts and are not executed pytest results.

The remaining numerical definitions and model variants are unchanged. New test
execution, numerical parity and the original full input audit remain pending
Slurm allocation access. Prepared validation and audit jobs use a fresh frozen
runtime and retain the earlier mathematical parity baseline.

## Findings from code and retained-report inspection

Code inspection traces publisher label `1` through canonical `attack`, cached
labels, BCE-positive training and positive-class probability output. CAN-MIRGU
IDs are parsed as hexadecimal integers, payload lengths come from serialized
bytes, timestamps remain physical seconds, and ingestion retains tied row order.
These are implementation observations; full runtime verification remains pending.

The original cache verifier's assertions could be disabled by optimized Python.
That verification weakness is corrected in the working tree and has a dedicated
regression case. It is not evidence that frozen inference used corrupt inputs,
and it does not explain the observed transfer result.

The saved GraphIDS report has elevated FPR in all 12 benign recordings
(21.7909%–78.3924%), rather than one isolated benign file. Aggregate benign-frame
FPR remains 75.0383%. The original non-DoS AP remains 0.0014190121, below its
0.0017864135 prevalence baseline. Neither observation establishes a root cause.
Elapsed time and bus gaps enter the feature vector as seconds; their source/
target range comparison is planned, not yet measured. No target threshold
search, label inversion, timing refit or checkpoint selection follows.

## Validation and resume

Ruff, Python syntax parsing, documentation lint and whitespace checks pass.
Fresh-process imports of all 14 domain modules and both CLI help commands pass;
the domain imports do not load Torch. For the package-move step, static AST
comparison confirmed unchanged bodies after import/path updates. The subsequent
simplification changes the shared operations listed above and still needs
numerical parity verification. Static checks are not numerical parity evidence.
All 121 historical
checked-in evidence hashes match. CPU tests, synthetic workflow, CUDA checks,
strict documentation build, new source upstream audit, full row verification and
bounded replay remain pending allocation access. The previous 290-test result
belongs to the frozen December 15 implementation.

The execution directory contains job scripts for validation, source correspondence,
plan preparation, full input verification, CPU/CUDA prefix replay and aggregation.
Use an authorized account when submitting. Validation runs the live checkout,
checking its source against the frozen audit runtime before and after, because
synthetic study preparation exercises Git snapshots. Real audit jobs execute the
frozen runtime. Keep failed receipts and do not re-use populated output paths.

Run the stages in this order after allocation access is restored:

```text
validate.sbatch + source-upstream-current.sbatch
prepare.sbatch
inputs.sbatch + cpu-replay.sbatch + cuda-replay.sbatch
summary.sbatch
```

Only advance after predecessor jobs succeed. A successful audit would establish
the declared input checks and bounded replay, not acquisition independence or
the cause of transfer failure. Record actual job IDs, results and distribution
findings here after execution; do not promote this pending record to a completed
empirical result.
