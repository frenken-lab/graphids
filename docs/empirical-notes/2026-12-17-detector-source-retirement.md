# Detector source-helper retirement — December 17, 2026

The owner authorized all three remaining retirements from the
[static consolidation review](2026-12-16-static-consolidation.md). Compute work
remains deferred for budget: no Slurm queries/submissions, pytest commands,
numerical jobs or checkpoint loading are performed in this pass.

The complete pre-edit source, tests, configuration and dependency files are
retained outside Git:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-source-retirement-20261217T155522Z/
```

`before-source.tar.gz` contains 417 files, including earlier uncommitted cleanup.
`before.json` records every file hash, archive hash, initial Git identity and
working-tree diff. The versioned retirement inventory is
`archives/detector-source-workflows-2026-12-17.json`. Existing frozen sources,
historical evidence, raw data, caches, scores and checkpoints remain unchanged.

## Retired paths

The retirement removes 13 production functions spanning 389 definition lines,
plus their unused imports and exporter-only table-name constant.

- Remove `detection/policy.study`, the source-only detector candidate grid, and
  its selection/DoS-floor test portions. Keep shared budget/allocation constants,
  live policy validation/application, normal-only calibration, threshold ties,
  integer-budget and descriptive report contracts. The literal gained/lost
  decision-count oracle formerly embedded in a selector test remains directly
  against the live comparison function.
- Remove `detection/io.read_saved_evidence` and its legacy conversion test.
  Current detector execution streams checkpoint scores directly. Keep packed
  `EventScores` reading/packing in `evaluation` and the live evidence writer,
  hash-bound profile loader and independent evidence coverage reader.
- Remove source-only profile fitters/exporters and their helper closure from
  `detection/profiles`, `detection/io` and `data/context`. The closure includes
  `fit_normal_id_profiles`, whose only remaining production consumer was the
  retired control fitter. Original fitting-isolation, sparse-count fitting,
  source export and selection tests remain in the pre-edit archive.

No fitter is moved into test utilities. Retained payload scoring tests use
literal sparse tables with independently hand-counted observations. Their
original tuple-keyed serial count oracle and probability/NLL formulas remain
independent of the production sparse lookup/backoff implementation. Causality,
label independence, block invariance, unsupported-payload abstention and wide
29-bit identifier checks remain. Wide-ID persistence exercises the live frozen
profile loader instead of the retired exporter.

Timing/control tests use explicit vehicle-local frozen tables. The predecessor
test now checks live `payload_fields`, including cross-block predecessors and
missing-byte sentinels, rather than the retired fitter's key-construction helper.
Assessment fixtures write authored tiny JSON/NPZ profiles using native IO. Their
statistical timing constants are explicitly synthetic and are not claimed equal
to the old fitted fixture tables. Legacy/missing-ID support, immutable extension
checks and schema-2/schema-3 calibration/decision assertions remain intact.

The live neural timing fits and their training-only tests stay unchanged, as do
model/EMA/checkpoint/resume code and independent model/gradient oracles. The
metadata acquisition-group consolidation mentioned in the earlier review is
outside these three retirements and is not changed here.

## Validation boundary

Static review checks exact AST equality for every retained definition in the
four changed production modules, unchanged independent oracle calculations,
unchanged protected model/calibration/normalizer tests, and absence of remaining
imports/calls to retired helpers. Ruff, formatting, documentation/whitespace,
archive integrity, configuration/CLI inspection and all 121 historical evidence
hashes pass without numerical execution. The archive verifies all 417 file
hashes; 654 local from-imports resolve statically. The original 416-file frozen
runtime also remains intact. Checks and scope are recorded in `static-review.json`
and `cli-inspection.json` in the execution directory.

These checks do not certify runtime behavior of the modified fixtures or the
current suite. CPU/CUDA tests and numerical parity remain unrun until compute is
funded. No scientific result or frozen-transfer explanation follows from this
retirement.
