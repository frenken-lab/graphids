# Timing support and parallel gap branches — December 5, 2026

The next source-development stage is implemented. It audits normal-training
support, extends missing ID profiles without altering existing fitted values,
and tests early-gap byte corroboration. An adaptive follow-up retains original
and newly supported gap rules in parallel, with separately calibrated thresholds.
The original selected system, checkpoints and historical normalizers are preserved.
See the [command reference](../reference/independent-detection.md#source-gap-refinement-experiment)
and [hash-bound result pointers](2026-12-05-gap-refinement.json).

## Support audit

The historical timing fit samples at most 65,536 physical rows per normal
training recording, then requires 32 sampled same-ID predecessor pairs. For
Silverado `0x140`, training has **714 frames and 713 physical pairs**, but the
global stride retains only **24**. Its full-pair median gap is about one second.
Lack of timing support was a sampling limitation, not absence from normal training.

Across both source vehicles, the audit reproduces 130 supported IDs and finds
19 sampling-limited IDs: one Impala and 18 Silverado IDs. The opt-in extension
samples each missing ID separately, using at most 65,536 evenly spaced pairs
per recording and the same 32-pair minimum. It retains original bus/pooled and
supported-ID statistics exactly, including recording resets. It uses only
verified-normal training queries. The historical fitting function and checkpoint
normalizers retain their original behavior.

## Experiment sequence and results

The first fixed source experiment, CPU job **17610958**, compared the extension,
a normal-training byte-transition q99 gate on early gaps, and their combination.
It retained the classifier-plus-novelty threshold and fitted zero-allowance gap
thresholds on verified-normal validation. No attack labels entered fitting.
The protocol was written before opening caches or scores.

The extension's global gap threshold rose from 64.7464 to 5,369.9363, improving
new-ID detections while suppressing useful older gap triggers. That observation
motivated a **second, adaptive** experiment, CPU job **17611030**. It keeps the
original gap branch and a branch supported only on newly profiled IDs, with
independent zero-FP thresholds and an OR decision. Its protocol links the first
report and was recorded before the follow-up scoring. This is reused-source
development; the sequence must not be presented as a prospectively independent
comparison or an untouched holdout.

All counts use the same 4,606 non-DoS positives, 31,878 DoS positives,
12,722,481 validation negatives and 3,248,139 verified-normal frames.

| Candidate | Non-DoS TP | Non-DoS recall | All-negative FP | Normal FP | DoS TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classifier + novelty | 3,922 | 85.1498% | 6,955 | 324 | 31,867 |
| Original gap, zero allowance | 4,046 | 87.8419% | 7,041 | 324 | 31,867 |
| Original selected gap, 25% allowance | 4,057 | 88.0808% | 8,227 | 303 | 31,867 |
| Extended gap | 4,099 | 88.9926% | 6,959 | 324 | 31,867 |
| Original gap with early-byte gate | 3,940 | 85.5406% | 6,975 | 324 | 31,867 |
| Extended gap with early-byte gate | 4,119 | 89.4268% | 7,407 | 324 | 31,867 |
| Parallel original + missing-ID gaps | 4,223 | 91.6848% | 7,045 | 324 | 31,867 |

The parallel prototype adds **177 non-DoS TP for four FP** over the conservative
original gap rule, and preserves every one of its frame decisions. Relative to
classifier plus novelty, it gains 301 TP with 90 additional FP and no lost
detections. Relative to the original selected policy, it gains a net 166 non-DoS
TP and has 1,182 fewer all-negative FP. Its normal FP increase from 303 to 324,
still within the original 324-frame allowance. Equal DoS TP counts do not imply
identical detected frames relative to the original selected policy.

The early-byte gate uses the next float above the vehicle normal-training
99th-percentile transition score: 3.116687830730145 for Impala and
3.170394374119797 for Silverado. It requires supported byte evidence for early
gaps and leaves late-gap support unchanged. It does not dominate the other
approaches and is retained as a reported hypothesis, without a percentile search.

The parallel prototype yields double spoofing **354/356**, triple **805/941**,
RPM **181/374** and Silverado force-neutral **11/56**. Compared with the original
selection, double and triple improve, while RPM drops from 213 and force-neutral
from 13. The new rule therefore does not improve every family. Impala DoS-2 FP
are 764 rather than the original selected policy's 2,123; the conservative gap
reference also has 764. This is not evidence of relabeled bus disruption or a
separately learned distinction between injected and legitimate early frames.

## Verification and remaining work

Final CPU Slurm job **17611029** passes **213 tests**. They cover a synthetic
global-stride blind spot, bounded ID samples, frozen-statistic preservation,
recording resets, training-only roles, byte abstention and independent gap scales.
The end-to-end fixture verifies report publication and every new artifact hash.
The real follow-up reproduces historical reference decisions per recording and
checks every baseline and conservative-gap detection survives in the parallel
arm. Ruff, formatting, docs lint, strict MkDocs and diff checks pass. All 19
original publication/provenance artifact hashes and the original source
report/system hashes are unchanged.

The first source experiment and adaptive follow-up have separate immutable
outputs. Their normal profiles, added evidence, branch thresholds, per-recording
decisions, source/dependency identities and hashes are retained. The follow-up's
branch gap thresholds are 64.74641532300085 and 5369.9363182723055. No neural fit,
target access, winner selection, system export or policy promotion occurred.

Next, implement a versioned frozen parallel-branch bundle and streaming
assessment scorer, with source-score reproduction and chunk/reset parity. Agree
explicit error and family-retention constraints before promoting a candidate.
The approved independent assessment roster remains empty; population provenance
review is still required before any independent improvement claim.

Receipts and both source reports:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-refinement-20261205T202809Z/`.
