# Publication follow-up — December 12, 2026

The follow-up executes the authorized repeat/control work, prepares a genuine
two-corpus source study, implements the locked uncertainty calculation and adds
the completed shared-model results to the manuscript. Independent assessment
remains pending: no ROAD frame has been used for fitting or scored by a model.

External receipts and job logs are retained under:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/publication-followup-20261212T165836Z/
```

## Matched seeds and graph control

`configs/experiments/shared_vehicle_repeats_v1.json` declares all four methods
and seeds 42, 43 and 44 before fitting. The frozen `repeats/` study reuses the
existing 8,526,701 training and 12,758,965 selection frames; it adds no raw copy
or event cache. All neural fits retain the original BCE, optimizer, schedule,
100 epochs and earliest-maximum aggregate-AP checkpoint rule.

`graph_mamba_no_graph` disables graph context in the existing classifier core.
An independent check verifies identical starting parameter tensors for the two
graph variants and verifies that disabled graph parameters receive no gradient.
Allocated unused graph weights remain present; report that distinction with
parameter counts. This is a matched BCE graph-context control, separate from
the historical joint-objective graph controls.

CPU job **58349763** passed five focused tests and froze the repeat study.
CUDA job **9016729** passed the serial graph output/state/gradient oracle and
bounded prefix training for GRU and both graph variants. GPU array **9016751**
contains nine neural fits, with three permitted concurrently, and requires the
successful CUDA gate. CPU array **58350003** contains three histogram fits.
They publish completion only after each full fit and selected-score report.
Queue/submission is not evidence of successful training or improved detection.

All three CPU histogram tasks completed with exit `0:0` (4:59, 4:54 and 5:01).
The neural array is awaiting GPU scheduling; its completed source reports remain
pending. No partial result is used to choose a method, seed or new threshold.

## Second corpus: original HCRL Car-Hacking

The [publisher](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset)
provides explicit T/R sender flags and DLCs. Its official linked archive was
downloaded once under a 2 GiB cap: **953,365,680 bytes**, SHA256
`c47c139142e83965fc74e416d76eee76dc8de48b3d6c6b639e44b663484c8de9`.
It remains compressed on disk; individual canonical CSVs are streamed from it.

The local curated train/test pieces begin and end at shared boundary timestamps;
both normal copies have the same normalized sequence hash. They must not be
treated as separate original acquisitions. The final reviewed cohort adds whole
publisher normal/DoS/gear captures to training and retains CTAT-only selection.
The original RPM/fuzzing selection proposal was excluded by the pre-fit overlap
review below. This tests a pooled source model; it is not a leave-one-corpus-out
or independent confirmation experiment.

Original HCRL normal text ends with one timestamp-only truncated record at
physical line 988,872. Preparation **58350217** correctly rejected it. The retained
original plan and a subsequent ingestion amendment allow exclusion of exactly
that terminal fragment, retaining its raw bytes in the archive/hash and recording
the physical line and text in the receipt. No ID or payload is reconstructed.
All other malformed input fails preparation. The retry is **58350231**.
That retry completed the normal conversion but hit a duplicate receipt-key error.
The corrected receipt publication job is **58350264**; it byte-verifies and reuses
the completed normal file/cache, then continues the other original captures.

`graphids/data/hcrl.py` parses publisher T/R labels, keeps DLC-exact bytes without
padding, preserves frame order and audits every bounded prefix-max clock repair.
The predeclared maximum correction is 1 ms; larger defects reject preparation.
Historical local HCRL derivatives and inspection are disclosed. These source
files are not certified untouched or approved as independent assessment data.

`configs/experiments/shared_multicorpus_v1.json` declares seed 42 and the same four methods and
hyperparameters. Each model shares weights across CTAT's two vehicles and the
HCRL vehicle. Pooled timing uses verified-normal training only. Its normal
source-selection threshold is based on the existing CTAT normal recordings;
HCRL has no separate normal selection acquisition in this design. Report this
asymmetry and all per-corpus results. Additional seeds in this new population
remain necessary before claiming repeatability there.

Several publisher captures have the same terminal timestamp. A pre-fit
SHA256 physical-frame overlap audit (**58350578**) excludes labels from the
identity and separately checks label conflicts. A frozen decision rule keeps
all HCRL source-selection captures outside the pooled study if any exact traffic
crosses HCRL fitting/selection roles; CTAT selection remains unchanged. The new
reviewed study is frozen separately by **58350592**; the provisional mixed-role
study is retained unsubmitted. Publisher capture IDs do not certify separate
original driving sessions. The fallback triggered, so the pooled model has no
HCRL selection-performance evidence, only CTAT source-development measurements.

The audit completed with **891,068 identical tail frames shared by every pair
of the four attack captures**, zero label conflicts and no within-capture
duplicate frame identities. The ambient capture has zero exact frame overlap
with the attack captures. The overlap rule triggered: **all HCRL RPM/fuzzing
selection captures are excluded**. The original mixed-role study remains
unsubmitted and is not an eligible training/evaluation result.

The reviewed study has **17,624,485 training rows** and the original
**12,758,965 CTAT selection rows**. HCRL contributes 9,097,784 training rows,
including the common tail in both DoS and gear captures: 8,206,716 distinct
HCRL physical-frame identities. Whole published training captures retain those
repeated rows with ordinary unweighted BCE; disclose their repeated exposure.
These are row counts, not independent acquisition or effective sample counts.

The reviewed `multicorpus-reviewed/` study is frozen. CPU histogram job
**58350611**, CUDA gate **9016898** and gate-dependent neural array **9016901**
are submitted. The neural array fits GraphIDS, graph-disabled GraphIDS and GRU,
seed 42, with one concurrent GPU task; the original repeat array allows three.
Each neural fit has an eight-hour wall limit. No two-corpus result is reported
before completion. Publisher capture IDs remain proxies rather than verified
original-session identities. There is no HCRL selection measurement in this design.

## Verification

CPU job **58350240** passed **261 tests** (47 deselected), the synthetic full
training/assessment workflow, Ruff, strict MkDocs, both Typst manuscript builds,
all **32** then-present evidence artifact hashes and all four pending-roster
rejections. Final focused job **58350317** passed **20 tests**, including the
per-corpus endpoint and rejection of modified cached labels and score artifacts;
one CUDA test was deselected. The previously completed CUDA oracle and prefix
gate are recorded above. These checks establish implementation behavior, not
new model effectiveness or independent confirmation.

Final receipt job **58350626** verified both frozen studies against every bound
input/cache hash, checked public configuration agreement, verified completed
histogram reports, preserved the four pending-roster failures, and passed Ruff,
strict MkDocs and both manuscript compiles. The compact
[shared-training review](../drafts/shared-training-review/README.md) and source
report bundle bring checked-in hash verification to **40 artifacts**; the
original 28 remain unchanged. Temporary overlap identity arrays were removed.

## Uncertainty and manuscript

`graphids/comparison_uncertainty.py` implements the original locked protocol's
two paired AP contrasts. Related groups close transitively before resampling;
draws are paired across models and stratified by vehicle. The computation uses
exact tied-score weighted AP, checked against scikit-learn and literal repeated
acquisition rows. Unknown labels are excluded; DoS recordings stay outside this
endpoint. Insufficient acquisition support or fewer than 95% valid draws yields
no interval. Eligible assessments must bind the same roster, model/timing locks
and exact physical-row score coverage. No real target bootstrap has run.

`docs/drafts/model-results.typ` now includes the completed December 11 source
comparison and its weak double-spoofing/fuzzing counts. A separate
`shared-comparison-evidence/` bundle contains byte-identical original reports.
Historical publication, evaluation and transfer review evidence is preserved.
Unfinished fits do not appear as measured results in the manuscript.

ROAD's [publisher record](https://zenodo.org/records/10462796) explicitly lacks
individual raw-message labels. Its original-session relationships and project
prior-use disclosure also remain unresolved. The original three-model locked
assessment protocol is unchanged; new source fits do not replace its candidates.
