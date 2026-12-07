# Fixed adjacent-byte context experiment — December 6, 2026

The [source context experiment](../reference/independent-detection.md#fixed-adjacent-byte-context-experiment)
is implemented and complete. It tests one normal-trained adjacent-byte hypothesis
against the frozen temporal-byte control. Both are ORed with the schema-3
additive detector at zero standalone normal-FP allowance. The hypothesis,
smoothing mass and calibration procedure were recorded before source-cache
access. [Hash-bound pointers](2026-12-06-payload-context.json) identify the source
report, score audit and verification receipt.

## Result: no incremental detections at the fixed operating point

Neither payload branch adds any source alert. All **44,332 base alerts** and all
frame decisions remain identical. The new payload model is not exported into an
assessment system or promoted.

| Source composition | Non-DoS TP / 4,606 | All-negative FP / 12,722,481 | Normal FP / 3,248,139 | DoS TP / 31,878 |
| --- | ---: | ---: | ---: | ---: |
| Frozen additive detector | 4,234 | 8,231 | 303 | 31,867 |
| Add temporal-byte control | 4,234 | 8,231 | 303 | 31,867 |
| Add adjacent-byte context | 4,234 | 8,231 | 303 | 31,867 |

Each standalone byte threshold is **22.459854547638272**, the next float above
its largest supported verified-normal validation score. Neither threshold is
selected from attack labels. Zero standalone branch FP is stricter than merely
requiring unchanged combined FP; this experiment deliberately uses the former.
The result concerns this fixed global threshold and composition, not every
possible context model or operating point.

## Hypothesis and training

For each byte after the first, the frozen context contains vehicle, CAN ID,
byte offset, the previous same-ID byte (or missing history), and the preceding
byte in the current payload. Joint counts back off with mass 32 to the existing
temporal-byte probability. First bytes retain that temporal probability; unseen
contexts back off exactly. Query observations provide causal history but never
update trained counts. Unknown vehicles, unverified payload lengths and untrained
current byte positions abstain.

Fitting uses **2,977,070 verified-normal training frames**, exactly matching the
archived base-profile recording identities and row totals. It learns
**2,421,147 joint states** across **1,199,120 contexts**, counting **16,788,884
adjacent-byte observations**. Temporal-byte tables, classifier evidence,
thresholds and all original detector parameters remain unchanged.

Of 12,758,965 source validation frames, **12,758,798** have complete base byte
position support. All eligible adjacent-byte contexts are observed in training
for **9,048,795 frames**, including **2,411,312 verified-normal frames**. These
coverage measures distinguish trained byte positions from observed joint
contexts; they do not establish independent performance.

## Why the fixed threshold yields no gain

Retrospective score-audit job **17638235** reproduces the threshold-setting normal
frame from the saved profiles. It is Silverado attack-free recording zero-based physical row
**1,256,056**, CAN ID **`0x1A3`**, with score **22.45985454763827**. It has a
single-byte payload, so adjacent-byte context does not change its score. The
frame is not an existing base alert. Its normal label and recording status are
preserved; this audit does not relabel or exclude it.

The highest context score among all remaining positive-frame misses is
**16.95753681028421**, below the fixed threshold. The model changes some miss
scores without making them trigger:

| Remaining-miss recording | Misses | Temporal median NLL | Context median NLL | Maximum context NLL |
| --- | ---: | ---: | ---: | ---: |
| Impala RPM | 161 | 7.8654 | 8.6872 | 9.1310 |
| Silverado force-neutral | 43 | 7.0139 | 7.8400 | 7.8400 |
| Silverado triple | 160 | 3.9416 | 4.0180 | 5.3915 |
| Silverado fuzzing | 6 | 15.7310 | 15.8507 | 16.9575 |

Thus the tested global zero-FP threshold prevents complementary detections even
though some context scores increase. No lower threshold, vehicle/ID-specific
cutoff or allocation is selected from these misses. Attack-capture negatives
remain distinct from verified-normal calibration exposure.

## Verification and next work

CPU Slurm job **17638027** passes **241 tests**, with 45 GPU/Slurm cases deselected.
New independent tuple-count and probability oracles cover recording resets,
missing history, unseen-context and single-byte backoff, future/label invariance,
trusted-training restrictions, abstention, exact temporal-control reproduction,
block-size parity and collision-free 29-bit CAN-ID keys. The real-cache source
fixture verifies report publication, alert retention and every artifact hash.

Source job **17638028** scores all **12,758,965 validation frames** after fitting
only the normal training cohort. The post-run verification checks all **88
output artifacts**, all **150 captured implementation identities**, and bitwise
equality of both composed decision vectors with the frozen base. Parent source
and candidate pointers and all **19 publication/provenance artifact hashes**
are unchanged. Ruff, formatting, docs lint, strict MkDocs and diff checks pass.
No neural inference or fit, target access or assessment-contract change occurs.

Keep the schema-3 detector unchanged. Before another source experiment, specify
a normal-only calibration hypothesis that addresses score comparability across
IDs/payload lengths, with minimum exposure and explicit total normal-FP
accounting. Avoid a search over thresholds using these attack labels or adding
another model without addressing the demonstrated global normal tail. Acceptance
limits remain unset. Acquisition/provenance review and approved independent data
remain necessary for publication; the real roster still approves zero evaluation
recordings.

Receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/payload-context-20261206T162244Z/`.
