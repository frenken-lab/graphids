# Independent detector composition — December 5, 2026

The offline detector pipeline is implemented. It separates classifier scores,
fixed ID novelty and optional specialists from a frozen, combined-budget OR
policy. The [reference guide](../reference/independent-detection.md) describes the
commands and assessment contract. No full fit or candidate evaluation was run.

## Source-development result

CPU job **17606331** compared the completed historical classifier-only objective,
normal-training statistical controls and the original selected joint/independent
payload comparators. Every saved row matched its source recording digest,
timestamp, CAN ID and label. Original classifier metrics reproduced before
selection. Each neural head retained its original aggregate-AP-selected epoch.
These are historical full-execution weights, not a fresh stripped-core fit.

The primary policy selected classifier plus novelty and a vehicle-local timing-gap
rule, with 25% of the remaining integer normal-FP allowance allocated to gap and
75% to classification. The selection requires a non-DoS improvement over
classifier plus novelty and a DoS-recall floor relative to the classifier alone.

| Primary-budget system | Non-DoS TP / 4,606 | Non-DoS recall | DoS TP / 31,878 | Verified-normal FP / 3,248,139 | All-negative FP / 12,722,481 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classifier alone | 3,770 | 81.8498% | 31,867 | 324 | 6,955 |
| Classifier plus novelty | 3,922 | 85.1498% | 31,867 | 324 | 6,955 |
| Classifier plus novelty plus gap | 4,057 | 88.0808% | 31,867 | 303 | 8,227 |

The normal-frame allowance is 324, an empirical 0.01% selection budget. Ties leave
some allowance unused. The chosen policy improves non-DoS TP by 135 over novelty
plus classifier, while all-negative FP increase by 1,272 over that comparator.
The normal-only allowance does not constrain negatives inside attack captures.
Equal DoS recall also does not mean identical DoS detections: one DoS TP is gained
and one is lost relative to classifier alone. Across all positives, the selected
policy gains 314 TP and loses 27 relative to classifier alone.

The grid also contains eligible historical neural-payload combinations, but the
primary winner uses the statistical timing specialist. This does not prove neural
specialists have no value or justify a fresh training run. The comparison took
491.35 seconds and peaked at 7.53 GiB host memory; timing excludes cached neural
inference. Full-precision metrics, thresholds, overlap, gained/lost decisions and
source/checkpoint identities are linked from the
[machine-readable summary](2026-12-05-independent-detector-system.json).

## Verification and limits

Final CPU job **17606827** covers the complete CPU suite, docs lint, strict MkDocs
build and both CLI help surfaces. CUDA fixture job **8889421** passed the bounded
calibration/evaluation and stream-parity test. Real historical-checkpoint CUDA
job **8889435** compared 128 source frames in 32-frame chunks against standalone
scoring: maximum absolute probability difference **1.1641532182693481e-10**, with
unchanged fitted buffers. Both Typst drafts compile. Ruff, formatting and diff
checks pass. All 19 original publication/provenance artifact hashes are unchanged.

The final assessment contract additionally requires explicit modality and rejects
suppression/masquerade from the primary injection-frame assessment. That metadata
change and its fixtures have separate final validation identities; the source
comparison's numerical modules and its original source hashes remain preserved.

The source export has an artifact SHA256 manifest, per-recording evidence and
reason flags, frozen policy and comparator policies. The final validation receipt
records current implementation hashes. An empty real assessment roster returned
`not_ready` before checkpoint or candidate-traffic access. Source-development
selection is not independent confirmation, an untouched holdout, operational
calibration, or a measured current-core training improvement. No second neural
model is automatically trained or promoted.

Receipts and generated report:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-system-implementation-20261205T173904Z/`.
