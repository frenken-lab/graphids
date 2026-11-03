# Payload-tail and timing-scope diagnosis — November 2, 2026

## Decision

The two planned diagnostics are complete. A specific unseen normal byte state
blocks the tight pooled payload budget. Separately, vehicle-local timing tables
give a much stronger double-attack control than the checkpoint's pooled tables
on identical rows. Releasing the inference upper clamp changes no scored attack
score and worsens aggregate timing ranking.

The next neural experiment should isolate **vehicle-scoped timing normalization**,
retaining the clip, raw fields, objectives and training budget. This is a
control-level finding, not an evaluated neural improvement. Define an explicit
normalizer/checkpoint identity and unknown-vehicle fallback before that ablation.
Keep the existing preset and verified checkpoint selected, and freeze confirmation/
calibration grouping before new full fits. The data priority is broader reviewed
normal coverage; do not make profiles adaptive to untrusted query traffic.

## What was compared

All **12,758,965 physical validation rows** match the saved pilot predictions and
reviewed source caches. All native local-gap scores reproduce exactly. The pooled
per-ID normalizers come directly from the original selected checkpoint; the local
tables come from the completed frozen control report. Only verified-normal
training queries supply either fit. Reserved target files are not opened.

Four timing controls vary table scope (vehicle-local or pooled) and whether the
query-time gap is upper-clipped before log normalization. Scale, fitted median
and IQR stay fixed, including their historical fitting clip. The unclipped arms
do not refit the tables or use future observations. Every arm and the original
classifier uses the **same intersection of supported predecessor rows**: 12,713,206
known frames, including 36,141 positives and 12,677,065 negatives.

Unknown labels stay excluded from AP; all unsupported positives stay in budgeted
recall denominators. Thresholds use only the two verified-normal validation
captures and the full 3,248,139-frame normal exposure denominator. The common
mask supports 3,239,294 of those frames. These are diagnostic selection-data
thresholds, not independent calibration or alerts/hour.

## Tied payload scores reflect missing training coverage

Silverado ID **`0x1A3`** has **26,625 normal training observations**, all with
the one-byte payload **`0x80`**. The reviewed-normal validation capture contains
**614 `0x00` observations**, a value with zero marginal training count. Each has
the same marginal probability `1 / (256 * 26626)`, giving NLL
**15.734820905471425**. Training marginal NLL is approximately 0.0000374.

At the 0.01% normal-frame allowance, at most **324 normal FP** are permitted:

| Score | FP above excluded tie | Excluded tie size | FP if tie included | Boundary group |
| --- | ---: | ---: | ---: | --- |
| Marginal | 0 | 614 | 614 | Silverado normal `0x1A3`, payload `0x00` |
| Transition | 2 | 613 | 615 | Same ID/value after unseen preceding byte `0x00` |

The first `0x80 -> 0x00` transition has a known training context with count
26,624 but pair count zero; its conditional NLL is **22.459855**. Subsequent
`0x00 -> 0x00` contexts were unseen in training and back off to the marginal.
The report attributes the whole boundary group and recomputes every tied frame's
score from frozen counts, rather than splitting the tie to spend a budget.

At the looser 0.1% allowance, **3,248 normal FP** are allowed:

| Score | FP above excluded tie | Excluded tie size | FP if tie included | Boundary ID |
| --- | ---: | ---: | ---: | --- |
| Marginal | 3,066 | 1,072 | 4,138 | `0x1ED` |
| Transition | 3,088 | 195 | 3,283 | `0x185` |

Both groups also belong to Silverado's normal validation capture; every tied
frame has a current byte value absent from normal training. The source report
includes complete byte counts, probabilities, predecessor availability and
examples, plus training/normal-validation score quantiles for every source ID.

This establishes a reviewed-normal coverage difference in the empirical profiles.
It does not independently identify a physical operating mode, prove new ground
truth, or justify fitting profiles on validation. Per-ID training quantiles are
in-sample and cannot establish future false-alarm guarantees. Finer floating-point
thresholds cannot split these exact ties; randomized decisions would not restore
missing normal coverage.

## Timing scope is consequential on matched rows

| Capture | Original classifier AP | Local clipped AP | Local unclipped AP | Pooled clipped AP | Pooled unclipped AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Impala DoS-2 | 0.979127 | 0.826358 | 0.826356 | 0.825638 | 0.825638 |
| Silverado DoS-4 | 0.980346 | 0.816212 | 0.815907 | 0.596977 | 0.596839 |
| Impala force-neutral-2 | 0.778327 | 0.536754 | 0.456966 | 0.522702 | 0.456111 |
| Impala rpm-2 | 0.309757 | 0.332474 | 0.328457 | 0.275818 | 0.274375 |
| Impala standstill-1 | 0.855627 | 0.675442 | 0.674333 | 0.674333 | 0.674333 |
| Silverado force-neutral-4 | 0.035646 | 0.005348 | 0.005269 | 0.005384 | 0.005363 |
| Silverado double-4 | 0.012035 | 0.627940 | 0.627935 | 0.019165 | 0.019019 |
| Silverado triple-4 | 0.593253 | 0.542489 | 0.542464 | 0.538470 | 0.538439 |
| Silverado fuzzing-4 | 0.052400 | 0.148524 | 0.124713 | 0.144102 | 0.129816 |
| Aggregate on common support | 0.934209 | 0.781547 | 0.776642 | 0.336719 | 0.332754 |

All columns within a row use identical scored frames. Fuzzing has only seven
positives on this support. Original full-cohort classification AP remains
0.925671; the 0.934209 aggregate above is a different population, not a new fit.

Double has **178 supported positives on `0x34A`** and **178 unsupported positives
on `0x140`**. On `0x34A`, the local Silverado fitted log-gap IQR is
**0.003784952**, whereas pooled IQR is **0.024594515**, approximately 6.5 times
larger. Median scale stays near 50 ms, and the log median stays near log(2).
The supported positive median signed deviation is **-123.89 local**, versus
**-19.02 pooled**. Identical numeric IDs across vehicles need not have identical
timing distributions or meanings; pooling materially broadens this scale.

At a 0.01% allowed normal-frame FPR:

| Double detector | TP / all positives | Capture FP | Achieved normal FP |
| --- | ---: | ---: | ---: |
| Classifier on common support | 7 / 356 | 414 | 324 |
| Local clipped gap | 177 / 356 | 545 | 324 |
| Pooled clipped gap | 0 / 356 | 1,113 | 323 |

The unsupported half remains misses in these denominators. The pooled threshold
is 147.785762, versus local 32.582222; these globally pooled normal thresholds
are diagnostic and not a production policy. Achieved normal FP differ by one
because of conservative ties. Force-neutral remains poorly ranked under both
scopes, and the classifier still performs better there; scope is not a universal
repair.

## Releasing the upper clamp is not supported

**None of the 36,141 common-support positives hits either scope's upper clamp.**
All four arms therefore give identical clipped/unclipped scores to each positive
within its scope. Releasing the clamp changes background scores and lowers
aggregate AP, especially on Impala force-neutral. A short preceding gap is below
the upper clamp; removing that clamp cannot restore a lost short-gap cue.

This isolates a plausible next input intervention: preserve separate vehicle
normalizer scales, while keeping the clip. It does not prove that a neural fit
will exploit the cue, that a GRU is required, or that scoped statistics will
transfer to an unprofiled vehicle. A future opt-in implementation needs explicit
vehicle metadata for normalizer lookup, a declared pooled fallback for vehicles
without an approved profile, strict new checkpoint/state identity and matched
source exposure. Vehicle metadata should not become a learned identity feature.
Target-normal adaptation remains a separately authorized protocol.

## Numerical check, validation and reproduction

An initial whole-table exact check stopped job **56958027** before scoring.
Probe job **56958114** showed all **97 scored per-ID tables match exactly**,
with one difference in the unscored pooled fallback IQR: **1.1102230246251565e-16**,
or two float64 ULP. The corrected audit still requires exact keys and all scored
ID rows; only the unused bus/fallback rows allow at most eight ULP, reported
separately. Predictions always use unchanged checkpoint buffers. No checkpoint
or completed source snapshot was edited. The failed attempt and probe remain at
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-diagnostics-20261102T225237Z/`.

Completed CPU job **56958144** passed with exit code 0 in **3m27s**, including
**160 CPU tests** (24 compute/CUDA cases deselected), full-cohort diagnosis and
artifact audit. Eight focused tests cover independent timing calculations,
clipping, vehicle pooling, future invariance, exact boundary-tie explanations,
unknown/unsupported denominators, target exclusion, corrupted inputs and the
bounded-unused-row numerical rule. No GPU, neural forward pass or optimizer ran.

Maintained script: [event_score_diagnostics.py](../../scripts/event_score_diagnostics.py).
Tests: [test_event_score_diagnostics.py](../../tests/test_event_score_diagnostics.py).

```bash
# Inside a CPU Slurm allocation. OUTPUT must not exist.
python -m scripts.event_score_diagnostics --controls PAYLOAD_CONTROL_ROOT \
  --output OUTPUT
```

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-diagnostics-20261102T230013Z/`.

`analysis/report.json` retains the common/native support, signed positive-gap
summaries, per-ID scales, whole boundary groups, byte examples, numerical audit,
thresholds and provenance. Eleven `timing-*.npz` archives retain all scores/masks
in physical row order. `artifact-audit.json` checks coverage, exact scored-ID
tables, native local-score reproduction, common support, inactive-clip identity,
finite scores/abstention, complete tie attribution, budget bounds and hashes.
The source/dependency snapshots, preparation/submission receipts and
`report-56958144.log` preserve the execution evidence.
