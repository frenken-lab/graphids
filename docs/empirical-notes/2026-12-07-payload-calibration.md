# Fixed normal-only payload calibration — December 7, 2026

Starting point: `9d7de66`. This experiment is isolated from unrelated working-tree
changes on branch `experiment/payload-calibration-20261207`.

## Hypothesis frozen before source access

Vehicle/CAN-ID/payload-length score scales differ enough that training-only
location/scale normalization may recover complementary detections hidden by the
single global raw-score normal tail. Keep both existing byte models fixed.
For each `(vehicle, CAN ID, physical payload length)` and each of the temporal
and adjacent-byte arms, use `z = (NLL - mean_train) / max(sd_train, 0.25)`.
The standard deviation is the population SD, in nats per byte. Scores for fitting
these statistics are resubstitution scores on the exact verified-normal training
cohort of the archived byte profiles; they are not held-out residuals.

Minimum exposure is **1,024 supported normal-training frames per group**, plus
**128 supported verified-normal validation frames per group**. Missing groups,
insufficient exposure, unknown vehicles, zero-length/unverified payloads and
unsupported byte positions abstain. There is no cross-ID/length/vehicle pooling
or adaptive fallback. Calibration exposure qualifies support only; validation
scores cannot change the training mean or SD. Recording histories reset and the
underlying frozen byte probabilities retain their causal definitions.

Fit one global threshold per normalized arm, strictly above its largest
supported verified-normal validation score (`nextafter(max, +inf)`). This is
normal-only empirical calibration, without an attack-label threshold search.
All verified-normal frames count in the total FP denominator, including
unsupported rows and existing base alerts. Every payload branch has **zero
standalone normal-FP allowance**, including on frames already flagged by the base.
Each is separately ORed with the frozen schema-3 additive detector. The composed
normal FP must equal the base's achieved count and stay within its original
`floor(0.0001 * N_normal)` allowance. No branch can spend that budget again.
Attack-capture negatives count in all-negative FP, never calibration exposure.

One bounded source comparison reports the frozen base, the two archived raw
arms (reproducing the prior negative result), and their two normalized versions.
These are matched controls for this one normalization hypothesis, not a grid or
selection procedure. Report frame-level original-alert retention plus family
and recording TP/FP changes, coverage, thresholds and threshold-setting normal
rows. Retain negative results. No neural fit/inference, target scoring, system
export, acceptance-policy change or automatic promotion is authorized.

## Result: normalization adds no detections

All five decision vectors are bitwise identical on all **12,758,965 source
validation frames**. Each composition retains all **44,332 base alerts**,
including false positives. The raw arms reproduce the previous negative result;
the normalized arms also add **zero TP and zero FP**. No additional scale floor,
exposure rule, threshold or allocation was tried after observing this result.

| Composition | Non-DoS TP / 4,606 | All-negative FP / 12,722,481 | Normal FP / 3,248,139 | DoS TP / 31,878 |
| --- | ---: | ---: | ---: | ---: |
| Frozen additive detector | 4,234 | 8,231 | 303 | 31,867 |
| Add raw temporal bytes | 4,234 | 8,231 | 303 | 31,867 |
| Add raw adjacent-byte context | 4,234 | 8,231 | 303 | 31,867 |
| Add normalized temporal bytes | 4,234 | 8,231 | 303 | 31,867 |
| Add normalized adjacent-byte context | 4,234 | 8,231 | 303 | 31,867 |

The total normal allowance is **324**, charged once against all 3,248,139 normal
frames. Achieved normal FP stays **303**, leaving 21 unused; every added branch
independently produces zero normal alerts. The 7,928 FP in attack-capture
negatives remain part of all-negative FP and do not become calibration exposure.

## Exposure and the surviving normal tail

The frozen normal-training cohort contains **2,977,070 frames**: Impala
`attack-free-2` (1,265,599) and Silverado `attack-free-3` (1,711,471), with exactly
the archived identities and row totals. Each arm has 149 observed ID/length
groups and **116 eligible groups**. Thirty-three fail minimum training exposure;
one of those also fails minimum normal-calibration exposure. There is no
fallback pooling. The scale floor is active in 66 eligible temporal groups and
73 eligible context groups.

Normalized scoring supports **12,660,343 source frames**, including **3,223,052
normal frames**, versus 12,758,798 and 3,248,139 for raw scoring. The 25,087
normal frames excluded by the new support rule remain in the total normal FP
denominator and retain their base decisions.

| Arm | Global normal-only threshold | Largest supported remaining-positive-miss score |
| --- | ---: | ---: |
| Raw temporal | 22.459854547638272 | 16.718086746913166 |
| Raw context | 22.459854547638272 | 16.95753681028421 |
| Normalized temporal | 89.83941800529678 | 35.84877302103527 |
| Normalized context | 89.83941800529678 | 42.718167276445676 |

The threshold-setting normal observation remains Silverado `attack-free-4`,
zero-based physical row **1,256,056**, CAN ID **`0x1A3`**, payload length **1**.
Its normalized score is **89.83941800529676**, below the next-float threshold.
It remains verified normal and is not a base alert. The group is fully eligible:
26,625 training frames and 20,155 normal-calibration frames. Its training NLL
mean is `4.631407653004708e-08` and population SD `2.2899593953672998e-07`, so the
declared 0.25-nat floor determines its scale. Normalization therefore preserves
the dominating tail rather than excluding the observation through low exposure.

The declared location/scale transform fails to add detections at the fixed
empirical zero-standalone-normal-FP operating point. This finding applies to
that transform and operating point. Training resubstitution, temporal dependence and reused
source selection also prevent an independent or probabilistic calibration claim.

## Family and recording retention

Every family's and recording's TP and FP counts are unchanged in both normalized
arms and both raw controls. Frame-level checks additionally establish retention
of the same alerts, not merely equal counts.

| Family | TP / positives | All-negative FP |
| --- | ---: | ---: |
| DoS | 31,867 / 31,878 | 2,570 |
| Double spoofing | 354 / 356 | 473 |
| Gear spoofing | 505 / 548 | 689 |
| Random-ID fuzzing | 166 / 172 | 2,158 |
| RPM spoofing | 213 / 374 | 256 |
| Standstill | 2,215 / 2,215 | 516 |
| Triple spoofing | 781 / 941 | 1,266 |
| Normal | 0 / 0 | 303 |

| Recording | TP / positives | All-negative FP |
| --- | ---: | ---: |
| Impala attack-free-1 | 0 / 0 | 0 |
| Impala DoS-2 | 25,947 / 25,954 | 2,123 |
| Impala force-neutral-2 | 492 / 492 | 245 |
| Impala rpm-2 | 213 / 374 | 256 |
| Impala standstill-1 | 2,215 / 2,215 | 516 |
| Silverado attack-free-4 | 0 / 0 | 303 |
| Silverado DoS-4 | 5,920 / 5,924 | 447 |
| Silverado double-4 | 354 / 356 | 473 |
| Silverado force-neutral-4 | 13 / 56 | 444 |
| Silverado fuzzing-4 | 166 / 172 | 2,158 |
| Silverado triple-4 | 781 / 941 | 1,266 |

## Verification and reproduction

The pre-run protocol and implementation were committed as **`284d8c9`**, before
the source job. CPU job **58231667** passes **226 tests**, with 45 GPU/Slurm cases
deselected, on the isolated `9d7de66`-based tree. Independent normalization oracles
cover population SD, zero variance, the scale floor, exact exposure boundaries,
length separation, recording pooling, trusted-only fitting, attack-calibration
exclusion, unsupported bytes, full CAN IDs, label/future invariance, frozen
parameters and JSON round trips. Existing byte tests verify causal probabilities,
recording resets and block-size parity. No unrelated uncommitted model or test
changes were included in this test tree.

Source job **58231668** executes the one declared comparison. Independent replay
job **58231691**, followed by final verification **58231712**, checks all
12,758,965 saved rows, bitwise raw/base decisions, independently reconstructed
normalized scores/support, normal budgets and family/recording retention. All
**130 output artifacts**, **148 implementation identities**, and **19 original
publication/provenance artifacts** are verified. All **319 original-worktree
files**, its Git status and its tracked diff remain unchanged. Ruff, formatting,
docs lint, strict MkDocs and diff checks pass.

The [hash-bound receipt index](2026-12-07-payload-calibration.json) identifies the
report, normalization parameters, frozen protocol, verification and acquisition
follow-up. Complete outputs and the exact `tests.sh`, `source.sh`, `history.sh`,
`verify.sh` and verifier sources are retained under:

`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/payload-calibration-20261207T162010Z/`.

From the isolated checkout, inside a CPU allocation with the project Python
environment, reproduce into a fresh output directory:

```bash
python -m scripts.event_detection_calibration \
  --context-report /fs/ess/PAS1266/graphids/dev/rf15/experimentruns/payload-context-20261206T162244Z/source-report/report.json \
  --context-report-sha256 f8e369192ac596f9f34d9bf8809882fb0c011776c6d3abd419a7ff99ca304007 \
  --output /new/path/payload-calibration
```

The runner refuses an existing output directory, altered input hashes or an
assessment/calibrated parent. `protocol.json` is written before source-cache
access. Scores and decisions reproduce deterministically; runtime and provenance
metadata need not have the same byte hashes in another run. The byte-model
counts, classifier evidence and schema-3 assessment contract stay fixed. No new
full neural fit/inference, system export or promotion occurs.

## Acquisition provenance

CPU job **58231674** extends the December 4 historical-use review with read-only
MLflow queries for the **99 previously identified CTAT evaluation runs**. It
reads recorded artifact locations and input-related parameter fields, without
metric values, predictions, checkpoints or local candidate traffic. **None of
the 99 recorded artifact roots is accessible at its recorded location.** The
only matching input parameter is a blank `dataset` value in 46 runs; no exact
input-file, manifest, session, acquisition or replay-base parameters were found
among the reviewed input-related fields.
The missing roots use the former `/users/PAS2022/rf15/graphids/mlruns/` layout.
This bounded check does not rule out relocated archives elsewhere.

This is a new negative provenance finding, not proof that any recording is
untouched. Restore those historical input artifacts, or reconstruct exact file
manifests from equivalent acquisition/cache evidence, before clearing prior use.
The 16 upstream normal-log leads and proposed injection captures still require
original acquisition/session and replay-base lineage. No approval field or
existing review artifact was changed. **Zero independent evaluation recordings
are approved**, which remains the publication blocker.

## Next steps

1. Prioritize acquisition and historical-use evidence: recover the 99 missing
   artifact roots/manifests and trace the 16 normal leads plus proposed injection
   captures to original sessions and replay bases. Missing links cannot approve
   independence; preserve separate fitting, calibration and evaluation groups.
2. Keep the schema-3 additive detector and both negative payload experiments.
   This result gives no reason to export or promote the normalized branch.
   Preserve the threshold-setting frame's verified-normal label.
3. Before any further source comparison, declare how group-specific normal tails
   and training/calibration shift will be handled, with exposure/fallback rules
   and one total normal-FP budget. Do not tune a scale floor or threshold to the
   disclosed misses or add another payload model to bypass this result.
4. Set explicit all-negative FP acceptance and family/recording/DoS retention
   requirements, then freeze a candidate and protocol only after independent
   acquisitions are approved. Source gains, if later observed, remain exploratory.
   No new full neural fits or automatic promotion.
