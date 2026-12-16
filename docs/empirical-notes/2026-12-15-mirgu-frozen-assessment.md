# CAN-MIRGU frozen external-dataset assessment — December 15, 2026

The project owner clarified the prior-use question: **“no used hcrl and
can-train-and-test”**. In context, this discloses no previous CAN-MIRGU project
use; the earlier datasets were HCRL and CAN-Train-and-Test. It does not ask the
owner to reconstruct the external dataset authors' implementation. The retained
MLflow metadata search corroborates this limited disclosure but is not a
certificate covering every unrecorded activity.

The earlier [ingestion preparation](2026-12-15-mirgu-evaluation-preparation.md)
and its unapproved roster remain unchanged historical evidence. A separate,
hash-bound admission review permits a bounded frozen external-dataset point
assessment. The publisher describes a separate collection on an anonymous 2016
electric vehicle; original session boundaries within that corpus remain
unresolved. All 37 previously proposed recordings therefore share one
conservative union group. This avoids assuming that files are independent
acquisitions and keeps every target outside fitting, selection and calibration.

Sources are the [author paper, sections IV-A–C](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf)
and [author repository](https://github.com/sampathrajapaksha/CAN-MIRGU).
The PDF is retained as a web-provider text extraction because a direct download
returned HTTP 403; it is not represented as original PDF bytes. The repository
README is retained separately. Publisher descriptions and byte identities support
the review; exact acquisition/session ancestry is not invented.

External immutable plans, new roster, implementation snapshots and job receipts:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/mirgu-frozen-assessment-20261215T205750Z/
```

## Endpoint and claim limits

The main endpoint remains the 37-record proposal: 12 benign and 25 original
injection captures. One mixed DoS/fuzzing capture remains outside the main
endpoint under the pre-score metadata decision; one pure DoS capture remains
secondary, leaving 24 non-DoS attack captures. Publisher-derived suspension and
masquerade data remain excluded. No recording is selected from model outcomes.

The three original December 11 seed-42 models, timing profiles and thresholds
remain locked. The original protocol SHA256 remains
`7c6cdf44d2122dabfb9e515336dc5a1b9b40a277a5f61ca561e9db3c0bc562a1`.
There is no target weight fitting, timing fitting, threshold calibration or
checkpoint selection. State resets at each published recording boundary, as
specified before scoring; the conservative uncertainty group does not join
streams. Prior agent format/metadata inspection is disclosed and every
`untouched` flag remains false.

One union group cannot support the locked acquisition bootstrap minimum of five
groups and two per vehicle. The uncertainty disposition must be insufficient
support, without an interval or statistical-superiority claim. Independent
normal calibration remains inadmissible. The anonymous vehicle does not support
an identifiable make/model holdout claim. Frame false positives are not incident
alerts per hour.

## Explicit resource amendment before target scores

The final metadata-only compatibility check found **646 IDs** in
`Fuzzing_random_IDs.log` and **620 IDs** in `Multiple_attacks_2.log`. The previous
GraphIDS runtime rejects more than 512 retained IDs. Its 8,388,608 graph-token
guard also cannot admit 16,384 frames with 646 retained identifiers. These are
ingestion counts, not model measurements.

The assessment explicitly raises only the rejection guards to **1,024 IDs** and
**16,777,216 graph tokens**, preserving all IDs, physical frames, chronological
state and the original chunk length. No learned dimension, parameter, feature,
timing buffer, attention calculation or threshold changes. The code already
constructs state for encountered IDs rather than allocating a learned table by
the guard value. The new optional execution declaration accepts only those two
integer guard increases and must be hash-bound in the reviewed roster before
assessment. Each worker retains it in its protocol, and paired analysis requires
the same declaration across methods.

This is an explicit pre-score execution-resource amendment, not an assertion
that the entire runtime configuration stayed unchanged. Tests require identical
weights and exact predictions on supported traffic, and complete finite scores
with 646 retained IDs where the original guard rejects. A real frozen source
checkpoint equality check on four original chunks must also pass on the GPU
before it sees target traffic. Original defaults and historical studies remain
unchanged.

## Execution receipts

Preflight job **58412078** completed successfully: **290 CPU tests passed**,
47 were deselected, Ruff and formatting passed, and all **97** existing local
evidence artifacts retained their hashes. The frozen corpus condition is ready;
normal calibration is still rejected. Runtime source was frozen after these
checks. No historical model, threshold, protocol or unapproved-roster artifact
was overwritten.

Cache job **58412104** completed in 8 minutes 8 seconds, publishing all 37
recording caches with **121,028,289 frames**. The cohort has **227,129** publisher
positive labels overall and **215,596** non-DoS positives. Its benign component
retains **106,479,422 frames**. These counts reflect only the previously declared
mixed DoS/fuzzing exclusion; no model outcomes define the population.

Histogram job **58412159** completed successfully in 11 minutes 34 seconds.
Neural job **9089270** completed successfully in 18 minutes 8 seconds. Its real
source-checkpoint guard check covers **65,536 source frames**, with **zero changed
logits** and **zero maximum absolute difference**, before neural target inference.
It then runs GraphIDS and GRU sequentially. Maximum worker memory was about
28.1 GiB for the tree and 33.5 GiB for the neural job; both used a declared
64 GiB allocation rather than the earlier unsubmitted 24 GiB templates.

## Complete frozen point results

Every method scores all **121,028,289 frames** across the same 37 recordings.
The non-DoS endpoint has **120,686,502 frames**, including **215,596 positives**.
Its positive prevalence, and hence exact constant-score AP, is
**0.0017864135294931326**. Absolute source/target AP changes also reflect their
different prevalence and attack composition; method comparisons within this
target cohort share identical rows and labels.

| Method | Non-DoS AP | Non-DoS TP / 215,596 | All-negative FP | Normal FP / 106,479,422 | Normal frame FPR | DoS TP / 11,533 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphIDS | 0.0014190121 | 40,145 | 82,856,992 | 79,900,317 | 75.0383% | 80 |
| GRU | 0.0023813997 | 64,030 | 16,939,457 | 12,770,560 | 11.9935% | 3,149 |
| Histogram | 0.0321082428 | 161,427 | 88,935,714 | 78,671,104 | 73.8839% | 8,342 |

GraphIDS shows **poor frozen transfer** in this evaluated condition. Its non-DoS
AP is below the constant-score baseline; its non-DoS recall is 18.6205% while
75.0383% of benign frames exceed the source threshold. GRU has higher observed
AP and recall with fewer false positives than GraphIDS, reversing the source
false-positive ordering. Histogram has the highest observed AP and recall,
with a high false-positive count. Even the lowest benign-frame FPR, GRU's
11.9935%, greatly exceeds the source-normal 0.01% selection budget.

These are descriptive fixed-condition results, not statistical superiority or
deployment evidence. A different threshold cannot change the ranking AP. No
target threshold search, refitting or favorable-checkpoint replacement follows
these measurements. All families, secondary DoS results and false positives
remain reported. The cause of transfer failure is not isolated by this study.

Paired-audit job **58412351** completed successfully in **10 minutes 34 seconds**.
It verifies original model/timing/threshold identities, all paired physical-row
coverage, canonical/cache label equality on every frame and exact agreement
between the reported AP and its independent AP calculation. All three observed
AP values agree exactly. Its disposition is **insufficient acquisition support**:
one conservative group, zero resamples attempted, no intervals or superiority
conclusion. The locked support rules are unchanged.

Dependent evidence-export job **58412353** completed successfully and retained
all full-precision reports and family results in the separate
`docs/drafts/mirgu-frozen-evidence/` bundle. The full paper, component manuscripts,
shared variant table and current work notes now incorporate the point result.
The abstract, discussion and conclusion identify the transfer failure; the
source result is not substituted for it.

## Final verification and remaining work

Documentation/PDF job **58412553** passed. A rendered-page review caught missing
table punctuation from Typst's inline semicolon parsing. Editorial-only job
**58412591** fixes the AP/count separator and caption sentence, clarifies the
prior-use disclosure prose, and passes the same document/artifact checks. The
first build and its source/receipt identities remain retained separately. All
numerical, admission and resource evidence remains unchanged after that edit.

The full paper is **19 pages**. All three PDFs compile, documentation lint and
strict MkDocs pass, **111** row-aligned score arrays are verified, and **185**
cache-array identities are retained for future reproduction. Cache identities
are explicitly recorded after the completed read-only assessments. The final
five manuscript source copies and three PDF identities match their current
files. The new evidence bundle has **24 artifacts**; all **97** earlier artifact
hashes remain unchanged, for **121** verified local artifacts. The runtime code
still matches the tested frozen snapshot: **290 CPU tests passed**, plus the real
GPU checkpoint guard-equality check. All submitted jobs completed successfully.

The completed result is a bounded external-dataset point assessment, not an
acquisition confidence interval, independent-normal calibration or deployment
demonstration. Stronger claims need documented independent sessions and a
prospectively separated calibration/evaluation design. Any new development from
these observed CAN-MIRGU outcomes must disclose that use and define new
assessment boundaries; the corpus cannot silently become untouched again.
