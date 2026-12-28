# Acquisition-group consolidation — December 18, 2026

This continues the uncommitted cleanup after `b424936`. The cumulative production
and test diff was reviewed against the dependency, static-consolidation and
detector-retirement records. The owner's compute budget remains exhausted: no
Slurm queries/submissions, pytest, numerical execution or checkpoint loading is
performed. Auxiliary payload training, EMA and supported schemas stay retained.

The complete pre-edit checkout, including the four existing untracked archive/
documentation files and earlier uncommitted changes, is preserved at:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/acquisition-group-consolidation-20261218T181844Z/
```

`before-source.tar.gz` contains 427 files; `before.json` records their hashes,
the archive hash, Git head, initial status and cumulative diff. Earlier receipts,
archives, frozen runtimes, historical evidence and the installed environment
remain untouched.

## Shared mechanics and retained domain rules

`data/inventory.Components` now owns the path-based union/find implementation.
CTAT imports it rather than defining another implementation; inventory uses it
instead of its local index-based closure. The helper retains CTAT's lazy path
registration and minimum-root union rule. Iterative path halving replaces CTAT's
recursive compression, using the mechanics previously local to inventory.

CTAT still adds all candidate reuse links before processing selected source
proofs. Unselected intermediates therefore still participate in closure and can
be the stable minimum-path representative. Source coverage, alias mapping,
vehicle/clock/interface overlap, manifest identity and cross-role rejection stay
in `source_groups` and `acquisition_overlap`; both definitions have identical
ASTs to the pre-edit source.

Inventory still joins only equal declared group, content hash or alias/path
tokens. Component members stay in input order; published groups use the minimum
member path and records remain path-sorted. The code assigning reasons,
dispositions, counts and `approved_for_evaluation=False` is unchanged. Prior use,
inspection, ambiguous vehicle identity and ingestion defects still propagate
conservatively; no connected component establishes acquisition independence or
approval. The distinct CTAT overlap and inventory exclusion rules remain explicit.

Two existing metadata tests are strengthened: inventory closure checks its
literal group map with forward and reversed record order; CTAT closure includes
an unselected path smaller than either selected path while retaining cross-role
rejection and target exclusion. These modified tests have not been executed.

## Validation boundary

Validation receipts are stored in this execution directory. Static review checks
the shared minimum-root union body, the adapted inventory path-halving AST, CTAT's
retained definitions, unchanged inventory link-token construction and unchanged
disposition/publication logic. It also checks local from-import resolution,
snapshot integrity and the exact set of files changed since the pre-edit snapshot.
All 427 snapshot file hashes verify, and 420 pre-existing files remain byte
identical. All 655 local from-imports resolve statically; the new import creates
no module cycle. Ruff, formatting, documentation lint and whitespace checks pass.

All 121 historical evidence hashes and the original 416-file frozen runtime pass
their existing read-only checkers. The detector-retirement archive and receipts
also retain their recorded hashes. No current-checkout runtime correctness or
numerical parity follows from these checks. Pytest, modified detector-fixture execution,
checkpoint/resume validation and the full transfer-input audit remain pending.
The prepared isolated job validates `b424936`; later funded validation must also
cover this checkout separately. Configuration and dependency files are unchanged
in this pass; an automatically injected `git_sha` is not a scientific setting.
