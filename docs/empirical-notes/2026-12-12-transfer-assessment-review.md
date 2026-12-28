# Transfer assessment preparation — December 12, 2026

The follow-up locks the three completed shared models, reviews their family
tradeoffs, reconciles retained historical input metadata and checks a new ROAD
corpus candidate. **No target was scored and no assessment recording is approved.**
The [review bundle](../drafts/transfer-review/README.md) retains compact receipts.

## Locked models and source family review

`configs/experiments/shared_transfer_assessment_v1.json` binds each checkpoint,
timing profile, source threshold and source report by SHA256. GraphIDS is the
primary candidate because it has the highest source non-DoS AP; GRU and histogram
remain declared controls. These are individual learned models without the older
detector's novelty or timing branches. Selection uses reused source evidence,
not independent confirmation.

At the same source-normal budget, the family counts expose important regressions:

| Source family | Positives | GraphIDS TP | GRU TP | Histogram TP |
| --- | ---: | ---: | ---: | ---: |
| DoS | 31,878 | 31,833 | 31,873 | 25,156 |
| Gear spoofing | 548 | 519 | 520 | 532 |
| RPM spoofing | 374 | 123 | 266 | 148 |
| Standstill | 2,215 | 2,215 | 2,215 | 2,207 |
| Double spoofing | 356 | 5 | 5 | 0 |
| Triple spoofing | 941 | 776 | 870 | 0 |
| Random-ID fuzzing | 172 | 1 | 4 | 88 |

GraphIDS is not uniformly best by family. GRU improves RPM/triple recall; the
tree detects more fuzzing frames and gear-spoofing frames. GraphIDS nevertheless
has the highest non-DoS AP and the fewest total negative-frame alerts. No new
threshold, checkpoint, specialist or training run was selected from these misses.

The locked assessment distinguishes source-frozen thresholds from thresholds fit
on separate approved normal acquisitions. Weights and timing profiles stay fixed.
It predeclares non-DoS AP as primary and paired acquisition resampling with two
declared contrasts. The uncertainty procedure is a specification; no target
bootstrap or statistical superiority test has run. Fewer than five eligible
acquisitions, undersized vehicle strata or insufficient valid resamples produce
an explicit insufficient-support result, not a frame-independent interval.

## Historical input reconciliation

CPU job **58347937** passed 11 focused tests and ran the new
`scripts.event_transfer_review` metadata review. It reads metric **names** and
allowlisted data parameters, never numeric outcomes, predictions or weights.

| Finding | Count | Meaning |
| --- | ---: | --- |
| CTAT evaluation runs | 99 | Same historical dataset-level activity as the December 4 audit |
| HCRL Survival Analysis evaluation runs | 32 | Additional activity found by examining all experiments |
| CTAT exact-hash input declarations | 70 / 232 | Recording bytes named in historical prepared source splits |
| CTAT path-only input declarations | 76 / 232 | Prepared input paths; exact version/scoring still unresolved |
| CTAT directory preparation references | 232 / 232 | Every inventory file has an alias in a previously prepared directory |
| Retained cross-vehicle split manifests | 13 | Metadata survived the storage cleanup |

These categories overlap. A prepared split establishes declared inputs, not that
every file reached a model evaluator. Directory references do not establish raw
file-version identity. Missing file-level scoring records do not prove absence
of historical use. Historical inventory statuses remain unchanged; no candidate
is cleared or newly certified untouched.

## Additional normal logs and attack backgrounds

Forty commit-pinned `can-ml` pre-attack directory listings enumerate 224 logs.
An outcome-blind plan selected every non-normal pre-image whose byte length
matches one of the 32 earlier normal-log receipts: **28 logs**, at most
**628,473,646 streamed bytes**, with no traffic retained.

Ten exact identities verified after one paced retry; 18 remain unresolved because
Bitbucket returned HTTP 429. The retry stopped when the rate limit persisted.
All ten verified hashes match normal logs. In particular, the four extra Impala
logs `accessory-3/4` and `attack-free-3/4` appear as published RPM/speed attack
backgrounds. They cannot be treated as new independent driving acquisitions
solely because they were outside the curated normal-file inventory. This proves
the byte identity of the pre-images; it does not by itself prove which local
post-attack file was historically scored. Other original session/replay links
and file-level inspection history remain unresolved.

## ROAD candidate and ingestion check

The publisher's [ROAD archive](https://zenodo.org/records/10462796) was downloaded
under a 1 GiB archive cap. Its **556,718,276 bytes** match published MD5
`cab184cfc2fe12c0834bc46188c0f330`; a SHA256 receipt is retained. The archive's
3,116,155,286 uncompressed bytes were not expanded to disk.

The metadata-based proposal includes all 12 ambient and 16 original in-log
injection captures. Within each dynamometer/road stratum, ambient names are sorted
by SHA256 and alternate between calibration and evaluation: six calibration and
six normal evaluation captures, plus all 16 injection captures for evaluation.
These are proposed roles, not approved independent acquisitions. Thirteen
derived masquerade versions and four accelerator-effect captures are excluded
from this primary attacker-origin injection endpoint. The latter contain no
injected messages in the published capture. The
[dataset paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879)
explains these distinctions and the obfuscation.

CPU job **58347983** checked all **25,845,582 physical frames** in the 28 proposed
logs, with **zero clock defects and zero classic-CAN frame-format defects**.
Exact uncompressed-log hashes and whole-sequence content hashes were recorded.
No complete sequence duplicates were found. Measured spans agree with metadata
within 1.2e-7 seconds. This is ingestion QC, not sender-label verification.

ROAD supplies injection intervals, IDs and payload patterns rather than a
per-frame sender identity. Labeling every frame inside an interval positive
would change this project's supervised endpoint. A verified frame-label mapping,
or a separately predeclared proxy endpoint, is required before scoring. The
anonymized clocks start at artificial offsets and cannot establish original
session separation. The vehicle make/model is withheld, so vehicle-model novelty
cannot be verified. Project-level prior use/inspection disclosure is also pending.

ROAD remains outside all source fitting and selection. This work has **not**
trained a multi-corpus model or completed a cross-corpus performance assessment.

## Remaining requirements and storage

The concrete pending roster has complete inherited source-group declarations
and zero target entries. To proceed to scoring, supply hash-bound evidence for
original acquisition/replay groups, prior-use disclosure and verified labels;
calibration and normal evaluation must use separate acquisitions. If ROAD's
sender-origin labels cannot be established, choose a compatible labeled corpus
or explicitly define a separate interval/proxy task before computing results.

The existing 19 publication/provenance artifacts remain hash-bound and unchanged.
Only the approximately 0.52 GiB ROAD archive and small review artifacts were added;
the earlier 431.39 GiB cleanup remains effective. No full archive extraction,
new event caches or training jobs were created by this review.

Final CPU job **58348014** completed with exit `0:0`: **15 tests passed**, one
GPU test deselected, Ruff and format checks passed, all 19 original evidence
hashes matched, and all four transfer mode/axis readiness checks correctly
rejected the unapproved roster. Documentation lint, a strict site build and both
Typst manuscript compilations passed. The
[validation receipt](../drafts/transfer-review/validation.json) binds those outputs.

External receipts:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/evaluation-followup-20261212T140630Z/
  locked-assessment-protocol.json
  source-family-review.json
  source-group-declarations.json
  assessment-roster-pending.json
  historical-review/report.json
  upstream/index-stage4.json
  preimage-plan.json
  preimage-identities.json
  preimage-identities-retry.json
  road-metadata/receipt.json
  road-assessment-candidates.json
  road-ingestion-qc.json
```
