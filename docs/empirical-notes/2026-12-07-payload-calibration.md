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

## Results and reproducibility

Pending the one declared run. The runner writes the same hypothesis and hash-bound
inputs to `protocol.json` before opening source caches. Full evidence, frozen
normalization parameters, decisions, family/recording retention and artifact
hashes will accompany the report.

## Acquisition provenance

Zero independent evaluation recordings are approved. Continue metadata-only
review of acquisition/replay bases and exact historical input identities;
missing reuse links cannot establish independence. This remains the publication
blocker regardless of this reused-source experiment's outcome.
