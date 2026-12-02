# CAN-Train-and-Test: seed confirmation and component controls

Updated November 23, 2026. The user confirmed CAN-Train-and-Test as the corpus for
the next evaluation stage. The active event-model source cohort already uses
this corpus. No additional dataset is assumed.

## Completed weight screen and conditional follow-up

Reconciled December 1, 2026. All previously pending training and reporting
completed November 23. Weight fit **8751577** completed at 17:57:34 EST in
1h31m37s; completeness **8751578** and comparison **8751606** exited 0.
The weight-0.1 study is
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-payload-weight01-20261123T171416Z/`.
`weight-results.json` retains weight **1.0**: 0.1 failed non-DoS AP, family macro
AP and last-20 mean AP criteria, passing only the aggregate floor.

Publication artifacts are under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-publication-controls-20261123T171416Z/`.
Conditional **8751732** completed at 18:00:30 EST. Its receipt records joint
seeds 43/44 (**8756811/8756814**) and no-graph seeds 42/43/44
(**8756818/8756821/8756824**). Each fit, gate and completeness report exited 0.
Joint and no-graph repeat reports **8756816/8756826** completed, followed by
component report **8756827** at 20:46:48 EST. Do not duplicate these submissions.
Slurm joint job names still say seed42; frozen configs and reports verify actual
seeds 43/44 and distinct initialization hashes.

`component-results.json` checks matched initial-state hashes and 100 complete
training epochs for each pair, with 132 updates and 8,526,701 training frames
per epoch. No-graph minus graph mean differences are -0.075369 non-DoS AP,
-0.061023 family macro AP, -0.043499 recording macro AP and +0.094535 last-20
mean AP. Every seed has lower selected non-DoS/family AP without graph, but
better late stability. Each model uses its own aggregate-AP-selected checkpoint.
Three seeds describe optimizer variability on reused source selection, not
independent acquisitions or statistical significance.

The switch removes classifier attention/gating over preceding per-ID hidden
states. Temporal encoding, normalization, causal state and payload history
remain; graph-private parameters remain allocated but inactive. This comparison
neither establishes Mamba's necessity nor replaces simpler baselines.

The immediate follow-up is structural classifier-only execution, bounded parity
and frozen preparation of the five missing BCE graph-on/off controls. No new full
fits or target scoring are submitted. The historical classifier-only seed-42
result remains an anchor with its original implementation provenance.

## Implementation verification

CPU job **17102655** passed **150 tests**, with 32 allocation/GPU cases
deselected. CUDA job **8751688** passed **182 tests**, plus independent
serial/optimized bounded and public-launch checks for both graph settings.
CPU preparation/report preflight **17102941** verified both possible payload
recipes, unchanged cohorts/manifests, frozen source cloning, and exposure/stability
analysis against the completed weight-1 control.

The old/default-path comparison used the weight-screen frozen implementation
against the new default-true implementation, with reference/official temporal
backends and dropout 0/0.1. Outputs and carried states matched bitwise in the
bounded fixtures. CPU gradients matched bitwise; maximum CUDA gradient difference
was about 1.5e-11, with nonzero differences also observed when repeating the old
implementation. The first parity attempt, **8751683**, stopped on an overly
strict bitwise CUDA-gradient assertion. The recorded old-vs-old comparison and
small numerical tolerance replaced that assertion; model code did not change.
These checks are bounded equivalence evidence, not an assertion of bitwise
full-training reproducibility across CUDA runs.

## Metadata-only evaluation inventory

`ctat-inventory.json` binds hashes of the existing inventory, reviewed manifest,
provenance and split plan. Job **17102941** regenerated the corrected inventory.
It opens neither raw target captures nor target scores. The 232 canonical CTAT
files form 158 groups under known reuse links:

| Metadata disposition | Canonical files |
| --- | ---: |
| Source-used or connected to source through reviewed reuse | 38 |
| Previously inspected diagnostics or connected reuse | 16 |
| Excluded pending vehicle-identity review | 12 |
| Candidates pending provenance and historical-inspection audit | 166 |

These categories do not establish independent driving acquisitions. Sampled
fingerprints establish known overlap, not absence of other overlap. Candidate
status is not an untouched-holdout claim. Earlier prototype inspections of
Traverse/Forester normal/DoS captures remain disclosed.

The vehicle-identity conflict is concrete: the same audited content is aliased
as `set_01/test_04_unknown_vehicle_unknown_attack/double-3.csv` and
`set_02/test_01_known_vehicle_known_attack/double-3.csv`, while the bundled README's
set mapping implies different vehicles. Twelve such alias groups are excluded
pending upstream identity proof. The current reviewed source cohort is outside
these conflicting groups. The audit does not infer vehicle identity from folder
names when those names disagree.

The corpus contains 16 canonical normal, 168 injection, 16 suppression and 32
masquerade files. Total normal spans before any reference/calibration/test split
are approximately 0.70 h Impala, 0.32 h Traverse, 0.40 h Silverado and 0.28 h
Forester. These are corpus spans, not independent calibration exposure. Report
actual normal alert counts and exposure; low false-alarm-rate certification is
not supported by these durations alone.

Freeze a provenance-reviewed capture roster, model/checkpoint selection and
calibration protocol before event-model target scoring. Keep target loaders
explicit; do not relabel target records as source to bypass the existing source
filter. Preserve checkpoint-owned timing normalizers. Report injection-frame
metrics separately from suppression stress cases and masquerade: all-zero
suppression frame labels do not make those recordings verified-normal traffic,
and removed-message counts do not supply incident start/end intervals.

## December 1 classifier-core implementation and preparation

CPU validation **17445477** passed **169 tests** (22 GPU cases deselected),
documentation lint and a strict documentation build. A100 gate **8834903**
passed **191 tests**, independent serial/optimized output/state/gradient checks
on bounded source segments, and the public Lightning launch smoke. These are
implementation checks, not new full learning results.

Evidence and immutable validated source:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-classifier-core-20261201T193035Z/
```

`prepared-study/study.json` records **five prepared suites**, each with its own
gate/fit/report scripts, source/config/dependency hashes and no accepted full-fit
job IDs. It binds historical reports by hash. The requested full-fit allocations
would total 15 A100-hours (five 3h limits); peak packed prediction storage across
all five is 8.56 GiB before headroom and other artifacts. Actual full-core training
time is unmeasured; the tiny bounded timing is not a production throughput estimate.
No full training, target scoring or calibration was submitted.

Frozen-source parity **8834930** completed with exit 0 in 33 seconds. Its
`frozen-parity.json` binds the November 23 classifier module hash and verifies
identical shared initial tensors, carried states and optimizer updates under
controlled RNG. Reference-backend logits/gradients matched exactly; official CUDA
maximum logit/gradient differences were 8.94e-8 / 1.19e-7. The core has **322,945**
allocated/trained parameters versus **624,513** allocated / **322,945** trained in
the historical zero-payload-weight model. The removed 301,568 parameters belonged
to the inactive payload head. Tiny timings are descriptive; process memory
measurements with both models resident do not establish isolated model savings.
This remains bounded equivalence, not full-training reproducibility evidence.

## December 2 readout consolidation

The existing model class now exposes the classifier sequence directly, with
private helpers for tiled graph aggregation and historical payload forecasting.
Only full execution transfers forecast-only routing indices; graph-disabled
execution omits the combined projection bank. Per-stream node history, routing
capacity checks, parameter construction order, checkpoint keys and public
configuration/loss/score interfaces remain unchanged.

CPU job **17496654** completed with exit 0: **172 tests** (25 GPU cases deselected),
Ruff lint/format checks, documentation lint/strict build and verification of the
original five prepared suites. A100 job **8847057** completed with exit 0:
**197 tests**, bounded independent serial/optimized checks at one/two streams,
and public launch smoke checks for classifier-core and full joint presets.
The suites were verified without re-preparation or submission.

Before/after comparisons bind December 1's immutable model source and the new
source by hash. Eight CPU cases and sixteen CUDA cases cover full/classifier-only
execution, graph enabled/disabled, dropout 0/0.1, two streams with repeated IDs,
carried state and two optimizer updates. CUDA checks use reference and official
temporal backends. Initial tensors/configurations and construction/execution RNG
states match exactly. CPU outputs, gradients and parameter updates match exactly;
maximum CUDA output, gradient and parameter differences were respectively
**1.4901161e-7**, **2.3841858e-7** and **5.2154064e-8**, within existing tolerances.
Carried graph/temporal states and optimizer updates passed. No numerical tolerance
was relaxed. This is bounded refactor parity, not full-training reproducibility,
throughput or detection-quality evidence.

Evidence and immutable validated source:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-core-readout-20261202T174151Z/
  source/
  validation-submission.json
  readout-parity-cpu.json
  readout-parity-cuda.json
  cpu-tests.log
  cuda-gate/
  prepared-study-verification.log
```

No full fits, target scoring or calibration were submitted. Final handoff receipt
edits are prose only and follow the validated source snapshot.

## December 2 ID novelty and optional EMA

The [research reference](../reference/event-novelty-and-ema.md) records primary
citations, equations, defaults, implementation differences and deferred candidates.
The novelty rule remains a separate saved-score diagnostic; EMA is opt-in for
classifier-only execution. Defaults and the five frozen suites remain unchanged.

CPU study **17499088** completed historical seed-42 classifier-only and joint
saved-score reports. All **12,758,965 frames** per comparator align with source
caches and original classifier metrics reproduce. At the **0.01%** empirical
normal-frame FPR budget, fuzzing detections increase **12/172 → 164/172** for
classifier-only (selected epoch 74) and **1/172 → 164/172** for joint (epoch 75).
Novelty itself detects 163/172 and adds zero FP across **12,722,481 validation
negatives**. Both combined classifiers retain **324 FP / 3,248,139** normal
selection frames. Profiles fit only known vehicles' verified-normal training IDs.
These historical full-execution controls are not fresh core replications, and
reused-source gains do not establish independent or zero-shot generalization.

Final CPU job **17499207** exited 0: **181 tests** (27 GPU cases deselected),
Ruff, docs lint/strict build, independent novelty recount and frozen-study
verification. A100 **8848247** exited 0: **208 tests**, bounded independent checks
and public launches for EMA and plain core. The lifecycle gate includes parameter
and RNG parity, skipped windows, buffers, independent states, dual best/latest
selection, epoch-boundary resume, public test loading and inference device moves
that remain writable for later training. No tolerance was relaxed.

Initial gates **17499086/8848179** passed 180/206 tests before the additional
device-lifecycle case and correction. The first focused check **17499064** caught
a changed legacy error message; the shared profile helper now preserves it.

Evidence:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-novelty-ema-20261202T184751Z/
  source/                         initial validated source
  final-source/                   final tested runtime
  classifier-novelty/report.json
  joint-novelty/report.json
  novelty-audit.json
  final-cpu-tests.log
  final-cuda-gate/
  final-prepared-study-verification.log
  validation-submission.json
```

The independent recount reads saved prediction shards directly, uses sorted ID
lookup and verifies report TP/FP, incremental counts, normal allowances and input/
output hashes without calling the reporter's decision calculations. Final
documentation receipts follow the tested runtime; code/config hashes match.
No full fits, target scoring or production calibration were submitted. EMA
learning quality remains unmeasured; local memory, focal loss and population
expansion remain deferred. The prepared component matrix is optional, not a
prerequisite for these implementation changes.
