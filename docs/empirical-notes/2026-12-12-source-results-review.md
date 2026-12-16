# Source-result verification — December 12, 2026

This follow-up checks completed fits from the
[declared repeat and pooled studies](2026-12-12-publication-followup.md).
It adds no training, threshold search or independent target prediction.
The original December 11 checkpoint/threshold locks remain unchanged.

External analysis, frozen code, plans and job logs are retained under:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/source-results-review-20261212T203825Z/
```

## Completed-score audit

`graphids/comparison_reporting.py` and the comparison CLI's `summary` command
verify completed study/report identities, raw/cache and checkpoint hashes,
physical-row score coverage, full epoch training exposure, the declared earliest
maximum aggregate-AP epoch and the strict source-normal threshold. Every saved
metric is recomputed from the selected float32 score vectors and reviewed labels.
Means, sample SDs and paired differences are published only for complete declared
seed sets. An unfinished method stays explicitly missing; no partial winner or
replacement seed is chosen. These statistics describe fitted-seed variability
on reused source selection, not acquisition uncertainty or independent evidence.

CPU job **58353876** passed six comparison workflow tests (one GPU test deselected),
including complete/incomplete seed-set handling and rejection of an altered saved
FP count. It also verified the then-completed real reports in both source studies.
Job **58353916** froze the tested analysis code and dependency identities in
`analysis-source/` and `analysis-identity.json`. The refreshed complete graph-control
audit is **58353952**; the GRU repeats remain outside complete-set summaries while
their fits run.

The completed audit verifies all nine finished runs. The separate
[repeat evidence bundle](../drafts/source-repeat-evidence/README.md) is exported
by **58354004**, preserving original report and replay bytes.

| Method | Non-DoS AP, mean ± sample SD | Non-DoS TP, mean ± sample SD | All-negative FP, mean ± sample SD |
| --- | ---: | ---: | ---: |
| GraphIDS | 0.650178 ± 0.056528 | 3,606.0 ± 45.7 | 4,333.0 ± 715.7 |
| Graph-disabled | 0.617685 ± 0.001029 | 3,589.3 ± 149.9 | 4,374.0 ± 1,522.8 |
| Histogram | 0.288900 ± 0.228696 | 1,157.0 ± 1,593.8 | 2,259.7 ± 2,324.5 |

Paired GraphIDS-minus-disabled non-DoS AP differences are +0.091934, +0.023675
and −0.018130 (mean +0.032493; sample SD 0.055559). The corresponding TP changes
are +225, −125 and −50, with FP changes +741, −1,173 and +309. Triple-spoofing
TP changes are +114, −177 and −64; fuzzing changes are −2, −2 and 0.
Mean aggregate AP difference is −0.000440. This is a mixed source benefit,
not consistent graph-context efficacy or family retention. Three optimizer seeds
are not three independent acquisitions.

The histogram seed-43 zero-alert point and seed-44 single DoS TP remain included.
They follow the same strict normal-FP cap, including tied/saturated score effects;
no threshold is lowered retrospectively to recover detections.

## Checkpoint replay

`replay-plan.json` freezes exact float32 score equality and exact source-threshold
decision equality before replay. The worker runs the study's original frozen
inference code, reconstructs normal-training-only timing statistics, verifies
selected checkpoint identities and replays every selection frame. A discrepancy
fails the check with a receipt; it does not rewrite scores or relax tolerances.

CPU job **58353934** passed all three histogram seeds, including the seed-43
zero-alert operating point. The receipt has status `partial_passed` because this
job checks only the histogram subset of the four-method study. GPU job **9018712**
checks the six completed graph-on/off checkpoints. Whole-study replay jobs
**9018669** (CTAT repeats) and **9018670** (pooled source) depend on successful
completion of their respective training arrays. Each queues its frozen CPU final
summary only after exact replay succeeds. Output paths are
`replay-repeats/replay.json`, `replay-multicorpus-reviewed/replay.json` and
`final-*-summary.json`; downstream job IDs publish in
`final-*-summary-submission.txt`. A pending job is not a passing check.

**9018712 completed successfully:** all six graph checkpoints reproduce exact
scores and decisions over every selection frame. Its `partial_passed` status
refers to the graph subset, while the separate histogram subset also passes.
The complete four-method replay remains dependent on GRU completion.

The original December 11 GraphIDS seed-42 non-DoS AP is 0.742905; the newly
declared repeat's seed-42 value is 0.710502. They remain separate run cohorts.
Identical seed labels do not establish identical stochastic training trajectories;
the cause of this difference has not been diagnosed. The original run is neither
replaced nor counted as a fourth repeat. Fixed-checkpoint inference replay tests
a different property from deterministic refitting.

## Independent candidate: CAN-MIRGU

The [publisher record](https://archive.ics.uci.edu/dataset/1035/can-mirgu),
[author repository](https://github.com/sampathrajapaksha/CAN-MIRGU) and
[paper](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf)
describe publisher frame labels and separate benign days. The author folder's
metadata inventory contains 26 real-injection logs, five masquerade logs, five
suspension logs and 12 benign logs in six day folders. The vehicle make/model
is withheld, so this cannot support a specific held-out-make/model claim.
Derived masquerade and suspension files stay outside the proposed injection-frame
endpoint; suspension uses window labels rather than malicious observed frames.

The original bounded UCI download failed ZIP validation (**58353890**).
Container diagnosis **58353919** preserves the 520,860,717-byte artifact's SHA256
`121163e3e145cfe0d5977ff0bcc7937b279bddc18af6be039712db5f94ef8b7a`:
its sole member's local-header offset points to an empty-ZIP header, not a valid
member header. No traffic was extracted from that invalid container.

The public author folder is accessible. Metadata jobs **58353951** and
**58353958** preserve its listing and original 19,553-byte metadata file, SHA256
`a9cbb4b4482f31331a6847374e67f3f6021093c0fe673de155023735df0c4d6a`.
That file is not strict JSON: it has trailing commas, and `Multiple_attacks_2`
repeats `injection_interval_5`. It is preserved as publisher text without repair;
no labels or missing interval keys are synthesized from it. Folder membership
and timestamps alone do not certify original-session independence.

A separate plan selects the smallest listed original injection file and smallest
listed benign file by publisher byte size before opening traffic, under a combined
64 MiB cap. Format-only job **58353969** verifies both complete files:

| Publisher file | Complete frames | Benign labels | Attack labels | Clock regressions |
| --- | ---: | ---: | ---: | ---: |
| `Parking_break_attack.log` | 146,664 | 145,588 | 1,076 | 0 |
| `Benign_day1_file6.log` | 589,705 | 589,705 | 0 | 0 |

Both contain one `can0` stream and DLC-inferred payload lengths from the publisher
serialization; no independent DLC field or sender authentication is claimed.
This two-file check establishes neither whole-corpus ingestion quality nor label
accuracy. No model sees these files and no prediction is generated. The source
study roster and locked assessment protocol are unchanged. Full ingestion,
replay/derivation/session groups, endpoint review and project prior-use disclosure
remain necessary before any eligible target assessment. The prior-use question
is pending; no answer is inferred from absent local references.

## Remaining work

Final validation **58354046** passed Ruff, formatting checks, documentation lint,
strict MkDocs, both Typst manuscript builds and all **64** checked-in evidence
artifact hashes. The original 40 remain unchanged; the new repeat bundle adds 24.
The six focused workflow tests passed before the frozen real-score analysis.

Finish the three GRU repeats and the pooled graph-disabled/GRU fits, then verify
all declared checkpoints and publish complete-set comparisons without seed
selection. Pooled training combines CTAT and HCRL, but its selection measures CTAT
only, and it has just one declared seed. No HCRL selection, cross-corpus accuracy
or independent generalization claim follows from that study.

Resolve independent acquisition eligibility before running the locked assessment
and paired acquisition bootstrap. More source fits cannot resolve that evidence
gap. The project filesystem remains approximately 512 GiB used of 1 TiB; active
training, frozen histories and the existing evidence bundles are retained.
