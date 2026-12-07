# Source detector error attribution — December 5, 2026

The source-only diagnostic command is implemented and exercised on the frozen
December 5 composition report. CPU job **17608800** reproduced the baseline and
selected decisions on all **12,758,965 physical validation frames** from saved
evidence. It fitted no thresholds or profiles, accessed no assessment traffic and
exported no replacement system. The original selected policy remains unchanged.
See the [command reference](../reference/independent-detection.md#source-tradeoffs-and-error-attribution)
and [hash-bound result pointers](2026-12-05-detector-diagnostics.json).

## Tradeoff

The primary budget remains 324 FP among 3,248,139 verified-normal frames.
All-negative counts below include negative frames in attack recordings; their
denominator is 12,722,481. Non-DoS positives number 4,606 and DoS positives 31,878.

| Frozen source candidate | Non-DoS TP | Non-DoS recall | All-negative FP | Normal FP | DoS TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classifier + novelty | 3,922 | 85.1498% | 6,955 | 324 | 31,867 |
| Plus gap, zero normal-FP share | 4,046 | 87.8419% | 7,041 | 324 | 31,867 |
| Plus gap, 25% share, original selection | 4,057 | 88.0808% | 8,227 | 303 | 31,867 |
| Plus gap, 10% share | 4,067 | 88.2979% | 6,718 | 305 | 31,866 |

The 25% candidate pays 1,186 additional FP for 11 additional non-DoS TP over
the zero-share gap candidate. Both are on the frontier when aggregate DoS TP
cannot decrease. The 10% candidate dominates both in the two-dimensional
non-DoS recall/FP view, but loses one DoS TP and violates that floor. The full
frontier includes other candidates and equal-coordinate policies. Zero share
does not disable the gap rule.

No FP-increase cap was chosen for this run, so the diagnostic makes no new
recommendation. A cap and any DoS-loss allowance must be explicit development
choices; neither changes the original selection or establishes an independent
operating point.

## Attribution relative to classifier plus novelty

The original selected policy adds 2,441 FP and removes 1,169, a net increase of
1,272. It gains 162 TP and loses 27, a net increase of 135. Equal aggregate DoS
recall hides one gained and one lost DoS TP.

- **Impala DoS-2:** all 1,362 new FP occur on CAN ID `0xC1`, have an early
  normalized gap and lie within 0.1 seconds of a labeled positive frame. Three
  FP are removed. This identifies where to inspect the gap rule; proximity does
  not prove bus disruption or justify relabeling these normal frames.
- **Silverado double-4:** 178 of 179 remaining misses occur on `0x140`. All 178
  positive frames on this ID lack timing-profile support. Byte evidence is
  supported for these frames. Inspect normal-training timing coverage and
  periodicity before changing the support rule or adding another model.
- **Silverado triple-4:** all 24 lost TP occur on `0x1E5`; four other TP are
  gained, yielding the observed net loss of 20. All 160 remaining misses are on
  this ID and have timing support.
- **Impala RPM and Silverado force-neutral:** respectively 161 and 43 remaining
  misses have timing and byte support. Availability alone does not establish
  that either score separates attacks from normal traffic.

The JSON retains grouped counts, unknown-label coverage and earliest example
rows; CSV supports further inspection. Signed gap direction uses frozen
normal-training medians. Nearest positive-frame distance may use future labels
as retrospective metadata only; it never enters detector decisions or defines
trusted incident extents. The 0.1-second window was recorded before source
attribution, without a window search.

## Verification and remaining work

CPU Slurm job **17608799** passes **209 tests**, including an end-to-end frozen
source report round trip, evidence hash/coverage corruption checks and numerical
oracles for frontiers, proximity and changed decisions. Ruff, formatting, docs
lint, strict MkDocs and diff checks pass. All 19 original publication/provenance
hashes and the original source report/system hashes are unchanged. All ten new
diagnostic artifacts match their SHA256 manifest. No neural or streaming model
code changed in this diagnostic implementation.

Next: inspect normal-training support for `0x140`, evaluate a source-only causal
corroboration hypothesis for early-gap errors under an explicit protocol, and
continue acquisition/provenance review. The approved independent assessment
roster still contains zero recordings. These observations are reused-source
development evidence, not a measured independent detection improvement.

Receipts, JSON/CSV tables and SVG/PDF frontier figures:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-diagnostics-20261205T190221Z/`.
