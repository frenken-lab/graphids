# Static consolidation review — December 16, 2026

The owner has deferred compute work because the budget is exhausted and asked
for further simplification/consolidation points. No Slurm query, submission,
pytest command, numerical experiment or checkpoint load was performed in this
pass. The earlier dependency cleanup remains in the working tree.

The pre-edit source and review receipts are retained at:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/static-consolidation-20261216T215708Z/
```

`before-source.tar.gz` preserves 416 source/configuration/documentation files,
including the earlier uncommitted dependency changes. `before.json` records
their hashes, the archive hash, Git head and initial working-tree diff. Earlier
frozen runtimes, historical evidence, checkpoints and the installed environment
remain unchanged.

## Applied bounded changes

- Move `SourceSnapshot`, `snapshot_source` and `dependency_versions` from
  `exp/slurm.py` into `exp/provenance.py`. Comparison study preparation now imports
  its actual owner rather than scheduler submission. All three moved definitions,
  the existing source-identity function and every remaining Slurm definition have
  identical ASTs. Copy filters, dirty/untracked/deleted-file handling, hashes,
  provenance receipts and shared-environment linkage are preserved.
- Remove the CLI's unused Structlog configuration, environment-field processor
  and unused context-object storage. Repository search finds no Structlog logger
  acquisition or emitted events, no external caller of `configure_logging`, and
  no consumer of `ctx.obj`. Standard-library logging and the existing `--verbose`
  option remain. The previous dependency pass established a direct import; this
  deeper trace establishes that it only configured unused machinery. Remove
  Structlog's declaration and sole lock entry. All other third-party lock records
  remain identical to the pre-edit snapshot. MLflow system-metrics dependencies
  remain required and unchanged.
- Remove `data/recordings.read_rows`, a `list(iter_rows(...))` wrapper with one
  test caller and no runtime callers. The physical-row preservation test calls
  `list(iter_rows(...))` directly and drops its comparison against the identical
  wrapper. Its byte, ID, timestamp-tie, label, length and coverage assertions stay.
  Every remaining recording-module definition has an identical AST.

No scientific formula, fitting population, score field, model variant, checkpoint
loader, calibration rule or independent numerical oracle is changed.

## Remaining candidates, in recommended order

| Candidate | Current consumers and concrete reduction | Boundary to preserve |
| --- | --- | --- |
| Retire source-only detector selection | `detection/policy.study` is 101 lines, called only by `tests/test_detection.py`; current assessment calibrates a declared policy without running this candidate grid. Archive the selector and its selection-specific test portions with the historical source workflow. | Keep live `fit_policy`, tied-score thresholds, integer FP-budget oracles, policy application and descriptive assessment reports. Shared budget/allocation constants also validate live `Policy` objects and must remain. Retain the historical DoS-floor/selection evidence with its implementation. |
| Retire the packed-score conversion bridge | `detection/io.read_saved_evidence` is 51 lines, called only by its own legacy-conversion test. Active detector assessment streams model scores and publishes evidence directly. | Keep `evaluation.iter_score_chunks` for current packed-score operations and keep `read_evidence` as the hash/shape/coverage oracle for live `save_evidence` output. Archive the old bridge and its matching test. |
| Separate source profile construction from frozen scoring | `fit_controls`, `fit_payload_profiles`, `extend_timing_support`, `save_profiles` and `save_normal_profiles` are reached from tests/fixtures, not active CLI execution. Their fitting-only helper closure also includes `byte_keys`, `_table`, `_totals`, `normal_payload_recordings` and `data/context.fit_missing_timing_statistics`. The listed definitions total 214 lines. | Decide whether to retain a supported source-profile building workflow or archive that closure with the retired source workflow. Fixtures alone do not justify deleting scientific fit behavior. Preserve literal/count/probability scoring oracles, trusted-training boundaries and live neural timing fits. Frozen score readers and scorers remain active. |
| Consolidate acquisition-group closure ownership | `data/ctat.Components` and the local union/find in `data/inventory.audit_inventory` implement transitive closure separately. A single metadata-owned helper could remove repeated mechanics. | CTAT uses stable minimum-path representatives and includes unselected reuse intermediates; inventory propagates prior-use, identity and ingestion exclusions without approving data. Keep those distinct domain rules and tests. This is a small cleanup, lower priority than retiring unused workflows. |

The first two are bounded retirement candidates, not evidence of a model bug.
The profile change requires an explicit scope decision because it affects the
meaning of retained training-only tests. Do not move fitters into test utilities
and then use the same fitters as their own expected-output oracle.

## Deliberate separations

Keep independent NumPy/Torch feature construction, serial scan/gradient oracles,
acquisition-weighted AP, classifier-only/full execution and exact resume checks.
Keep model/representation schemas distinct and preserve schema-2/schema-3
detector allocation semantics. Earlier checkpoint inventory found retained
requirements for payload heads, EMA and vehicle timing; this pass retires none.

Do not turn the repeated CLI dispatch or receipt checks into a generic workflow
framework. Their protocol-specific admission, coverage and failure rules remain
more visible as direct code. Config output-layout methods and historical journal
readers also have different validation needs; merging them would add coupling.

## Verification limits

Static AST comparison, retained-lock-record comparison, Ruff/format and whitespace
checks pass. All 34 CLI help outputs match clean commit `b424936` in fresh
processes with training dependencies and removed packages blocked. All four
validated CLI recipe dictionaries also match, with automatically injected
`git_sha` recorded separately; no model or recording is loaded. Documentation
lint and all 121 historical evidence hashes pass at completion.
These checks establish mechanical consistency, not runtime numerical parity.
The prepared baseline validation remains parked until compute is funded again;
it validates `b424936`, not these subsequent working-tree changes.
