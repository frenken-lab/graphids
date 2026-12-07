# Original selection plus missing-ID timing — December 6, 2026

The [fixed additive source experiment](../reference/independent-detection.md#preserve-the-original-selection-and-add-missing-id-timing)
is implemented and complete. It adds the existing missing-ID timing branch to
the original selected detector, retaining every original frame alert. The
composition and input identities were written before source cache/evidence
access. This is an adaptive follow-up to the
[36-policy retention audit](2026-12-05-detector-retention.md), using the same
source population. [Hash-bound pointers](2026-12-06-additive-timing.json) identify
the results and verification receipt.

## Source result

The composition detects **177 additional non-DoS positive frames for four
additional false-positive frames**, retaining all **44,151 original alerts**.
Non-DoS recall increases from **88.0808% to 91.9236%**. Verified-normal FP stay at
303, within the original 324-frame allowance, and DoS TP remain 31,867/31,878.

All candidates below use the same 4,606 non-DoS positives, 31,878 DoS positives,
12,722,481 negatives and 3,248,139 verified-normal frames.

| Source policy | Non-DoS TP | Non-DoS recall | All-negative FP | Normal FP | DoS TP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original selected gap allocation | 4,057 | 88.0808% | 8,227 | 303 | 31,867 |
| Conservative parallel gaps | 4,223 | 91.6848% | 7,045 | 324 | 31,867 |
| Original selection + missing-ID branch | 4,234 | 91.9236% | 8,231 | 303 | 31,867 |

All 177 added TP occur in Silverado double spoofing, increasing detections from
177/356 to **354/356**. Added FP are two double-spoofing capture negatives and two
fuzzing capture negatives. Every other recording retains exactly its original
TP and FP counts. In particular, RPM remains **213/374**, Silverado force-neutral
**13/56**, fuzzing **166/172** and triple spoofing **781/941**.

This avoids the original-policy family regressions of the conservative parallel
candidate. It retains the original false positives too: all-negative FP increase
by four rather than decrease. Under the diagnostic definition requiring no FP
increase and no family TP loss, there is still no retaining improvement. Under
TP-count retention alone, both the original selection and this composition are
eligible. Neither requirement has been adopted as an acceptance rule. Relative
to the conservative parallel candidate, this composition adds a net 11 non-DoS
TP for 1,186 more FP and has 21 fewer verified-normal FP; triple recall is lower.
There is no universal winner across these objectives.

## Frozen composition and checks

The classifier threshold remains **0.020083731040358547**, the original gap
threshold **35.28594657495287**, and the missing-ID branch threshold
**5369.9363182723055**. Novelty and all fitted profiles remain unchanged. The
script performs no fitting, threshold search or neural inference. Its binary
`gap_additive` specialist encodes the OR of the two gap triggers; threshold one
is a binary decision encoding. Allocation metadata is inherited from the
original selection, rather than fitted to that binary score.

CPU Slurm job **17637133** passes **232 tests** with 44 GPU/Slurm cases deselected,
then replays all **12,758,965 source validation frames** with 8,191-frame chunks.
Gap scores, novelty, missing-ID scores and all support masks reproduce the saved
evidence exactly. Both the original selected and conservative parallel reference
counts reproduce. Every composed decision equals the original decision OR the
missing-ID trigger. No original alerts are lost, including original FP. The
missing-ID branch has **8,696 supported verified-normal frames** and triggers
none of them; combined verified-normal FP remain exactly 303.

Focused CPU job **17637079** passes five new checks. They cover one-frame and
larger chunks, preservation of original true and false alerts, unchanged
classifier thresholds/allocation, source-only access despite an inaccessible
reserved target, corrupted sidecars, mismatched evidence lineage and disabled
branch thresholds. New sidecars and decisions retain source digest, recording
and exact row coverage. The script writes a protocol before opening caches and
publishes no completed report when verification fails.

All **96 output artifacts** match their manifest. The **146 implementation
files** captured by source provenance match the current code. Original source
report/system and refinement identities are unchanged, as are all **19 original
publication/provenance artifact hashes**. Ruff, formatting, docs lint, strict
MkDocs and diff checks pass. Full-source classifier scores are reused from the
historical source evidence; this replay does not extend the earlier bounded
real-checkpoint prefix verification. No target recordings or neural weights are
opened by the new experiment.

## Next work

Choose an explicit all-negative FP cap and retention requirement before selecting
an assessment candidate. For example, a count cap of 8,227 relative to the
original selection excludes this composition; 8,231 permits its observed source
FP count. These examples describe the source tradeoff, not proposed operational
error-rate guarantees.

If this variant is selected for assessment, specify a versioned executable
contract and normal-only calibration procedure for the original allocated gap
rule plus the zero-allowance missing-ID branch. The existing schema-2 contract
supports only the conservative zero-allocation composition; its validation and
calibration semantics remain unchanged. This experiment exports no `system.json`
and does not promote a replacement.

The remaining detection work concerns supported-ID discrimination and causal
payload context, particularly RPM, force-neutral and triple spoofing. Record one
normal-only source hypothesis before its results; avoid ID-specific attack-label
thresholds or a new search over reused labels. Publication still requires
acquisition/provenance review: **zero recordings are approved for independent
evaluation**. These reused-source gains are not independent confirmation.

Receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-additive-20261206T154645Z/`.
