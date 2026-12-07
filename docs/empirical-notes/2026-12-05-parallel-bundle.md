# Frozen parallel candidate and streaming verification — December 5, 2026

The parallel-gap prototype now has a versioned research candidate bundle and an
assessment scorer. The [reference guide](../reference/independent-detection.md#export-and-verify-a-parallel-candidate)
documents export and assessment. [Hash-bound pointers](2026-12-05-parallel-bundle.json)
identify the candidate, verification reports and parent artifacts. Export does
not promote a replacement or establish independent performance.

## Frozen contract and assessment

Detector schema 2 binds the historical classifier checkpoint and normalizers,
original normal profiles, the extended timing-profile artifact, an explicit
added-ID mask and two gap thresholds. The extension must preserve every legacy
statistic and training identity. The source candidate retains thresholds
64.74641532300085 and 5369.9363182723055, with the original classifier-plus-novelty
threshold. Existing schema 1 systems retain their previous behavior.

The statistical stream accepts only chronological IDs, timestamps and continuity
metadata. Its bounded observed history contains timestamps for profiled IDs;
it never reads labels or future observations. A fresh state resets each recording.
Changed recording/digest/vehicle, repeated or missing rows and decreasing clocks
are rejected. Unknown vehicles abstain from both gap branches and novelty while
the classifier remains available.

The assessment path uses this same scorer. Approved normal-only calibration
independently re-estimates both zero-allowance gap thresholds and classifier
thresholds, preserving fitted profiles and masks. If either branch lacks supported
normal exposure, calibration returns `not_ready`. Calibrated evidence and saved
decisions use the new branch thresholds; evaluation restores that frozen system
and roster without adaptation.

## Verification and source reproduction

CPU job **17613187** passes **218 tests**. They include independent batch/stream
comparisons, chunk changes, first occurrences, recording resets, unknown vehicles,
invalid continuations, corrupted masks/artifacts and complete normal-calibration
then evaluation. Final export-fixture job **17613232** additionally verifies the
published evidence sidecars and rejects a corrupted replay artifact before a
system can be exported.

H100 CUDA job **17613255** passes the parallel calibration/evaluation fixture and
exports the real research candidate. Before publishing `system.json`, export
checks all **12,758,965 source validation frames**: both gap scores, novelty,
support masks, candidate decisions and per-recording metrics reproduce the
frozen refinement exactly. Statistical chunks contain 16,384 frames. Independent
CPU replay job **17613256** repeats the full comparison with 8,191-frame chunks,
also exactly. These are repeated checks on one reused cohort, not additional
independent exposure.

The export also verifies 128 classifier frames from each of the 11 validation
recordings: **1,408 total**. The maximum absolute probability difference is
**1.862645149230957e-09** against saved scores and **1.3969838619232178e-09**
against standalone execution, within the declared tolerances. Fitted neural
buffers remain unchanged. This bounds neural verification to recording prefixes;
full-cohort classifier evidence is retained from the historical source report.
No neural fit or full new classifier scoring run occurred.

| Frozen source candidate | Non-DoS TP / 4,606 | Non-DoS recall | All-negative FP / 12,722,481 | Normal FP / 3,248,139 | DoS TP / 31,878 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parallel gaps | 4,223 | 91.6848% | 7,045 | 324 | 31,867 |

These reproduce the adaptive source experiment; they are not new evidence of
independent improvement. The 324-frame normal allowance does not establish a
0.01% error rate across all negatives. All 130 candidate artifacts match their
SHA256 manifest, and the original source/refinement artifacts and all 19
publication/provenance hashes remain unchanged. Ruff, formatting, docs lint,
strict MkDocs and diff checks pass.

## Remaining errors and readiness

Source residual-audit job **17613375** locates 193 RPM misses on `0xC9`, 45
Silverado force-neutral misses on `0x1F5`, and 136 triple-spoofing misses on
`0x1E5`. All have timing and byte support. Double spoofing has two remaining
misses, one each on `0x140` and `0x34A`; both now have timing support. More
profile coverage alone cannot explain these errors. Score distributions and
retrospective attribution are retained for investigating discrimination and
causal payload context. Attack-capture negative frames are not verified-normal
calibration exposure; the audit fits or selects no new threshold.

The original selected policy remains unchanged. Aggregate gains coexist with
lower RPM and Silverado force-neutral recall, so error and family-retention
constraints remain a separate selection decision. The real assessment roster
approves zero recordings. Metadata preparation returns `not_ready` for missing
review evidence, acquisition/replay groups and approved evaluation records,
before opening assessment traffic or loading weights for assessment.

Next: complete provenance review and agree acceptance constraints before any
promotion, and test a specified source-only payload/context hypothesis for the
remaining supported-ID errors. The exported candidate is available for one
locked assessment when an approved roster exists.

Receipts and candidate bundle:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/parallel-bundle-20261205T215657Z/`.
