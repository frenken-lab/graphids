# Detection consolidation and dataset audit — December 7, 2026

The consolidation starts from calibration commit `1bb1bbe` on the isolated branch
`refactor/detection-consolidation`. The original working tree and its unrelated
uncommitted changes remain untouched. No new research neural fit, threshold
search, training-population change or promotion occurs.

## Implementation

`graphids.detection` is now a package with one implementation of policies,
normal profiles, artifact handling, analysis and prospective assessment. Normal
ID/timing profiles, byte transitions, adjacent-byte context, score normalization
and timing streams share the profiles module. Source loading, metadata-only
lineage checks, zero-allowance normal thresholds, count verification and
provenance/artifact publication are shared helpers.

The nine existing detection commands remain available. Their scripts parse
arguments and forward to grouped study, report and export workflows. Existing
flat Python modules forward to the package, including private byte-table helpers
used by older controls. The reusable source-manifest/cache helpers and source
provenance helper also have library implementations with their historical
script imports retained. Detection library code no longer imports detection
driver scripts for reusable helpers.

The public imports and callable signatures, policy identifiers, evidence names,
schemas 1–3 and saved artifact fields are preserved. Reporting the new
implementation naturally produces new provenance paths and hashes; historical
artifacts are not rewritten. Explicit lineage/schema checks and protocol-before-
cache ordering remain in the hypothesis workflows. The guide documents the
[package responsibilities](../reference/independent-detection.md#implementation-and-compatibility).

## Dataset findings

The [dataset selection guide](../reference/dataset-selection.md) explains the
audit command and exclusions. CPU job **58235901** checks all six registered
datasets through filesystem metadata, inherited configs, the historical frozen
system, the tracked multi-attack recording review and the existing
identity-corrected inventory. Supplied review inputs are copied into the external
receipt directory and hash-bound. No CSV contents, prediction arrays or neural
checkpoint parameters are opened by the audit.

| Dataset | Local CSV paths | Prepared / historical training recordings |
| --- | ---: | ---: |
| `hcrl_ch` | 10 | 0 / 0 |
| `hcrl_sa` | 13 | 0 / 0 |
| `set_01` | 70 | 5 / 5 |
| `set_02` | 74 | 0 / 0 |
| `set_03` | 80 | 5 / 5 |
| `set_04` | 86 | 0 / 0 |

The 333 paths do not establish 333 independent acquisitions. Existing CTAT
inventory entries/aliases cover 310 paths. HCRL's 23 paths have no file-level
entries in that supplied inventory. Filesystem root aliases resolve to the
same dataset container; cross-vehicle folders and content aliases remain
explicitly distinct from acquisition independence.

Both the prepared classifier core and historical classifier-only objective use
the same ten source training recordings. The reviewed Traverse recordings have
target roles. The current protocol excludes Forester after earlier diagnostic
inspection. HCRL is present but absent from the selected config and event
manifest; no supplied scientific rejection establishes that HCRL is unsuitable.
The audit retains four documented pending-derivation exclusions and the review's
malformed fuzzing/held-out-family limitations.

These findings explain the current study's scope. Previously inspected data
could be used for future training under disclosed provenance and a new reviewed
split. Missing ingestion/provenance evidence remains unresolved. No dataset list
or manifest role is changed here, and zero independent evaluation recordings
remain approved.

## Verification

Focused CPU job **58235835** passes **89 tests**, with three GPU/Slurm cases
deselected. Full CPU job **58235876** passes **244 tests**, with 45 GPU/Slurm
cases deselected. Existing oracles cover causal probability calculations,
recording resets, frozen profiles, support and FP budgets. New checks cover
legacy import identity, frozen dataclasses, all nine command help interfaces,
source-role rejection, shared publication and hypothesis protocol ordering.
Dataset fixtures forbid all CSV reads and cover inherited configs, target and
reference roles, aliases, reviewed derived inputs, unresolved evidence, pending
derivations, historical scope, missing manifests and altered input hashes.

Frozen-source CPU replay **58235916** performs no profile/threshold fitting or
neural inference. It loads the archived profiles and parameters, reconstructs
all timing/novelty scores through recording-local streams, reapplies frozen
normalization to archived byte evidence, and compares all five policy decision
vectors with their original saved artifacts.

| Verified quantity | Result |
| --- | ---: |
| Source rows | 12,758,965 |
| Original alerts retained | 44,332 |
| Non-DoS TP | 4,234 / 4,606 |
| All-negative FP | 8,231 / 12,722,481 |
| Normal FP | 303 / 3,248,139 |
| DoS TP | 31,867 / 31,878 |
| Historical artifacts verified unchanged | 348 |
| Publication/provenance artifacts unchanged | 19 |
| Original working-tree files unchanged | 319 |

Timing/novelty scores, normalized scores/support and all decisions are bitwise
equal. Every family's and recording's counts are unchanged. Frozen timing and
normalization parameters remain unchanged in memory. The original Git status
and tracked diff also match the pre-work snapshot. Both payload negative
findings are preserved. Ruff, formatting, docs lint, strict MkDocs and diff checks
pass. No new GPU run is needed for the numerical move; existing CPU assessment
fixtures exercise the reference backend, and the 45 marked GPU/Slurm cases are
explicitly outside this CPU verification.

The [receipt index](2026-12-07-detection-consolidation.json) binds the audit,
replay, test logs, scripts and metadata snapshots. Full artifacts are retained at:

`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detection-consolidation-20261207T181056Z/`.

## Next work

Use the audit report to distinguish additional available data from approved
training/evaluation populations. A broader training study requires a separate
declared split and reviewed manifests; it is not prepared or launched by this
change. Continue tracing acquisition/replay bases and historical use, preserving
the empty approved evaluation roster. Keep the current candidate, thresholds,
normal-tail negative findings and all-negative FP acceptance question unchanged.
