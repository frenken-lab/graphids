> Historical record preserved during the 2026-12-04 documentation pass. Earlier priorities, pending jobs and authorizations describe their original sessions. Current priorities are in [NEXT_STEPS.md](../../../NEXT_STEPS.md).

# CAN event model: evidence and implementation plan

Updated: 2026-12-02. Novelty/EMA research and implementation reviewed December 2;
completed November 23 results reconciled December 1. No new full fits are
authorized for this phase.

The established comparison candidate is **raw CAN frames plus normalized per-ID timing gap**, with
one stream, ordinary BCE and the joint normal-payload objective. Keep this path
small. The October 30 comparison is complete; weaker feature branches and their
generators were retired on October 31. The paired frozen-classifier pilot,
source-only failure report and causal diagnostic controls below are implemented
separately; other future improvements remain proposals. A pilot implementation
is not evidence of a model-quality gain.

## Current decision: reduce active execution to one classifier

Keep raw frames and pooled per-ID timing, Mamba, causal graph attention/gating,
normalization and BCE. Remove auxiliary payload forecasting from the new active
execution path, retaining raw payload bytes as classifier inputs. This is a
component-explanation baseline; joint weight 1 remains a quality reference.

`execution_mode: classifier_only` requires weights 1/0 and omits the payload head,
byte loss and forecast-only state. Historical full execution remains available,
including old zero-payload-weight runs. Cross-mode training resume is rejected.
Preparation never submits fits. The implementation/protocol is described in
[the event reference](../../reference/graph-mamba-events.md).

December 2 consolidation separates tiled graph aggregation and historical payload
forecasting into private helpers, leaving the classifier readout explicit. Unused
forecast-index transfers and graph-disabled projection-bank packing are omitted;
public interfaces and parameter initialization are preserved. CPU **17496654**
passed 172 tests and static/docs checks; A100 **8847057** passed 197 tests plus
bounded/public checks for core and joint presets. Before/after seeded parity
passed on reference and official backends, including carried multi-stream states
and optimizer updates. The five existing frozen suites verified unchanged. See
the [publication record](../../empirical-notes/2026-11-23-ctat-publication-controls.md)
for receipts and numerical limits. These checks add no model-quality evidence.

## Current additions: saved-score novelty study and optional EMA

See the [cited research reference](../../reference/event-novelty-and-ema.md) for
mechanisms, defaults, limits and reproduction. EMA is opt-in for classifier-only
execution and maintains independently scored live/averaged weights with resumable
shadow state. No EMA detection-quality result is claimed from implementation tests.
The separate fixed novelty rule uses verified-normal training IDs per vehicle,
abstains on unprofiled vehicles and is not installed as a classifier fallback.

CPU study **17499088** confirms the existing novelty mechanism against later saved
seed-42 classifiers: at the 0.01% empirical normal-frame FPR budget, fuzzing
detections rise **12/172 to 164/172** for historical classifier-only execution and
**1/172 to 164/172** for the joint reference, with zero additional validation FP.
This reuses source selection and known-vehicle profiles; independent confirmation
and operational calibration remain open. The five prepared component studies are
optional and deferred. Local recurrent memory, focal loss and new normal captures
remain proposals, not bundled interventions.

Final CPU **17499207** passed 181 tests, static/docs checks, the independent
saved-score recount and frozen-study verification. A100 **8848247** passed 208
tests and bounded/public checks for EMA and plain core. Evidence is under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-novelty-ema-20261202T184751Z/`.

## Completed November 23 follow-up

Weight-0.1 fit **8751577**, report **8751578** and comparison **8751606** completed
successfully. Its selected epoch was 64; aggregate/non-DoS/family AP were
**0.973980 / 0.728127 / 0.547097**, final AP **0.771106**, last-20 mean **0.862543**.
It failed all three relative criteria; retain joint weight **1.0**.

Conditional follow-up **8751732** completed and submitted joint weight-1 seeds
43/44 (**8756811/8756814**) and no-graph seeds 42/43/44
(**8756818/8756821/8756824**). All fits completed 100 epochs with exit 0, as did
their gates/reports and final reports **8756816/8756826/8756827**.

| Seed | Graph selected AP | No-graph selected AP | Graph non-DoS AP | No-graph non-DoS AP | Graph family AP | No-graph family AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.977915 | 0.977958 | 0.748073 | 0.621667 | 0.562426 | 0.460090 |
| 43 | 0.978994 | 0.980301 | 0.702885 | 0.697617 | 0.490383 | 0.479757 |
| 44 | 0.979666 | 0.974075 | 0.716900 | 0.622468 | 0.522079 | 0.451973 |

Each matched pair has identical initial states and complete per-epoch physical
exposure/update counts: 8,526,701 training frames, 132 updates, 100 epochs.
Removing graph reduced non-DoS and family AP in every seed, with mean differences
-0.075369/-0.061023, but improved last-20 mean AP in every seed (mean +0.094535).
Joint seed-44 final AP was 0.706012 and last-20 mean 0.751849; stable aggregate
winners do not establish stable training. These are reused-source, descriptive
three-seed results, not independent-capture confirmation or calibrated rates.

The source evidence is `event-payload-weight01-20261123T171416Z/weight-results.json`
and `event-publication-controls-20261123T171416Z/component-results.json` under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/`. Repeat input hashes reproduce.
The publication record preserves inventory limits and receipts.

## Completed bounded phase; comparisons prepared

The stripped classifier path is validated on CPU and official CUDA. The five
missing graph-on/off × objective-on/off comparisons are prepared without full
fit submission: classifier-core graph-on seeds 43/44 and graph-off seeds 42/43/44. Existing
classifier-only seed 42 is a historical anchor, not a fresh core replication.
Omitted payload-head initialization changes RNG draws; bounded mathematical parity
does not assert identical training trajectories. Preserve this implementation
qualification and require fresh matched runs before claiming controlled training
causation. Keep 100 epochs, recording order, 1e-4 and earliest aggregate-AP winner
selection fixed. Report groups, curves, stability, exposure and compute, rather
than promoting on aggregate AP alone. Mamba and timing necessity are not tested by
this matrix. These optional comparisons do not block bounded implementation of
the separately documented novelty study and EMA path; no full fit is submitted.

Implementation receipts: CPU **17445477** passed 169 tests and docs lint/strict
build; A100 **8834903** passed all 191 tests, bounded source checks and public
launch. All five missing suites are frozen, with no full fits submitted. See the
[publication record](../../empirical-notes/2026-11-23-ctat-publication-controls.md)
for immutable source, reports, preparation hashes and resource estimates.
Frozen-history parity **8834930** also passed: identical shared initial tensors,
reference outputs/gradients exact, official CUDA maximum logit/gradient differences
8.94e-8/1.19e-7. Allocated parameters fell from 624,513 to 322,945, retaining the
same 322,945 trained classifier parameters. This is bounded equivalence only.

## Historical independent-task controls: complete

Both independent fits completed all 100 epochs on November 23. Classifier
**8749095** exited 0 in **1h31m19s**; payload **8749098** exited 0 in
**1h09m09s**. Completeness reports **8749096/8749099** and final comparison
**8749114** completed with exit 0. This supersedes the running/pending status
in the preparation record below. Evidence is
`event-task-sharing-20261123T145455Z/task-sharing-results.json` under the same
experiment-runs root. The final comparison took 1m29s on CPU.

| Trained-head measurement at that head's own selected epoch | Joint recording/1e-4 | Independent |
| --- | ---: | ---: |
| Classifier-selected epoch, one based | 75 | 74 |
| Classifier AP | 0.977915 | 0.981063 |
| Classifier non-DoS AP | 0.748073 | 0.737780 |
| Classifier family macro AP | 0.562426 | 0.557570 |
| Classifier recording macro AP | 0.568355 | 0.558587 |
| Final classifier AP | 0.947504 | 0.980096 |
| Last-20-epoch classifier mean AP | 0.912145 | 0.970881 |
| Median adjacent-epoch classifier AP change | 0.007238 | 0.005600 |
| Payload-selected epoch, one based | 92 | 98 |
| Payload AP | 0.113552 | 0.017656 |
| Payload non-DoS AP | 0.178285 | 0.127046 |
| Payload family macro AP | 0.246556 | 0.097488 |
| Payload recording macro AP | 0.288024 | 0.080390 |

Classifier-only improves aggregate AP and late stability, but its broad-group
scores slightly regress. The last-20-epoch classifier ranges are
0.834646–0.961942 joint and 0.881866–0.980824 independent; earlier large swings
still occur in the independent curve. Double/RPM AP falls from
0.122044/0.300590 to 0.114496/0.252650, while triple improves from 0.662453 to
0.707796. Fuzzing remains weak (0.000837 joint, 0.000887 independent).
Payload-only regresses in aggregate and macro ranking; its selected AUROC is
0.226160 versus 0.523960 joint. A lower normal training loss cannot establish
useful anomaly ranking. No single-task model is promoted as a broad winner.

The report reproduces selected aggregate/recording AP and AUC from exact source-
aligned predictions, computes family/non-DoS groups from reviewed annotations,
verifies selected/final checkpoint hashes, and checks initial states plus every
epoch's complete physical/normal-byte exposure. Classifier-only has 13,200
updates; payload-only has 4,700, skipping 8,500 inactive windows. Equal normal
target exposure does not match Adam history or weight-decay updates. Twelve
unsupported payload positives remain explicit. No thresholds or targets are used
for this report. Plot job **8750468** exports the full curves as PNG/PDF/CSV.

## Recording 1e-4 recipe and independent-task preparation

The lower-learning-rate scheduling pair completed November 7. Gate **8368161**,
recording/interleaved fits **8368162/8368163** and report **8368164** all exited 0.
The report verifies 100 epochs, 13,200 updates and identical initialization in
both arms. Its root is
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-retention-20261106T151541Z/full-study/`.
This supersedes the pending learning status in the November 6 sections below.

| Measurement | Recording 1e-3 | Interleaved 1e-3 | Recording 1e-4 | Interleaved 1e-4 |
| --- | ---: | ---: | ---: | ---: |
| Selected epoch, one based | 49 | 37 | 75 | 49 |
| Selected classifier AP | 0.980453 | 0.975507 | 0.977915 | 0.967355 |
| Selected non-DoS AP | 0.613016 | 0.739008 | 0.748073 | 0.545061 |
| Selected family macro AP | 0.511287 | 0.506326 | 0.562426 | 0.483723 |
| Selected recording macro AP | 0.522919 | 0.525300 | 0.568355 | 0.510245 |
| Final classifier AP | 0.068690 | 0.276460 | 0.947504 | 0.229860 |
| Last-20-epoch mean classifier AP | 0.600568 | 0.345612 | 0.912145 | 0.522169 |
| Payload AP at classifier winner | 0.694936 | 0.838438 | 0.023836 | 0.053560 |
| Highest payload AP over all epochs | 0.854781 | 0.838438 | 0.113552 | 0.079152 |

Recording/1e-4 has the strongest late classifier stability and selected
non-DoS/family AP in this screen. Its last-20-epoch classifier range is
0.834646–0.961942 and median adjacent-epoch AP change is 0.007238, versus
0.046293 for interleaved/1e-4. Lower-rate recording still has weak double/RPM/
fuzzing family AP (0.122044/0.300590/0.000837), and its payload AP regresses.
No joint detector is promoted. All four arms share initial tensor/buffer hash
`8ba6b1a78b8ee5f2042fc8823f65a32956e8bb9681098b07e00f0c71af99402b`.
Schedules, exposure and per-chunk denominators match across learning rates;
the lower-rate source additionally contains the validated objective controls
and prediction-retention implementation. Cross-rate comparison is not a
same-source bitwise trajectory experiment. Current runtime matches the frozen
lower-rate control, which is the reference for the next objective intervention.

Use recording/1e-4, seed 42 and 100 epochs for the independent classifier and
normal-payload controls. Keep architecture, initialization, chronology, loss
denominators, full cohort and trained-head checkpoint selection fixed. Classifier
updates remain 132 per epoch; payload-only has 47 eligible updates and skips
85 inactive windows. Equal epochs do not imply equal optimizer budgets. Retain
actual updates and compute alongside normal-target exposure. Payload selection
still uses source attack labels. Disabled-head scores are untrained.

Preparation **Cardinal 17097447** audits the completed evidence and freezes the
standalone controls under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-task-sharing-20261123T145455Z/`.
Its `learning-rate-review.json` retains exact values and source-report hashes;
`protocol.json` retains the comparison rule and config/cohort checks. Each arm
uses its own existing CUDA gate → fit → completeness-report workflow. Inspect
existing receipts before any retry. Partial encoder sharing, weighting changes,
state refresh and fusion remain conditional follow-ups. Independent captures,
calibration and matched seed confirmation remain open.

Preparation completed with exit 0 in 19 seconds. Cardinal baseline analysis
**17097547** completed with exit 0 in 36 seconds: all selected source prediction
rows align and both joint heads reproduce exactly. The joint payload comparator
uses its own epoch **92**, not the classifier-selected epoch 75; its non-DoS AP
is **0.178285** and payload family macro AP is **0.246556**. Supported-frame AP
excludes unsupported frames; the report retains unsupported positive counts.

Both standalone suites are submitted. Classifier gate/fit/report are Ascend
**8749094/8749095/8749096**; payload gate/fit/report are
**8749097/8749098/8749099**. Each fit requires its own gate. CPU comparison
**8749114** depends on both completeness reports and writes
`task-sharing-results.json`, with each trained head compared against its own
joint-head winner, source-row/metric reproduction, family/non-DoS AP, initial
state and checkpoint hashes, actual target exposure and optimizer updates.
One-off analysis scripts and their hashes are retained outside Git in the
study root; frozen runtime/configs/manifests use the existing suite workflow.
`submission.json` retains all receipts. Both CUDA gates subsequently completed
with exit 0 in 3m02s each, passing **176 tests**, bounded output/cache/gradient
checks and public-launch smoke fits. Both full fits are running; their reports
and comparison remain dependent. No independent-model quality result is claimed
before those reports complete.

## 1. Current implementation and operating constraints

The active preset is
[`configs/experiments/graph_mamba_events_source.yml`](../../../configs/experiments/graph_mamba_events_source.yml).
Its model and representation use schema 2: 51 observation fields, a 35-field
forecast header, width 128, two Mamba layers, dropout 0.1, one A100, 25 epochs,
16,384-event chunks, a 65,536-event optimizer window and 8,388,608 graph tokens.
The classifier retains raw elapsed/bus timing; normalized same-ID gap, normalizer
support and first-seen indicators supplement the raw observations.

- [x] Fit timing statistics only on reviewed, verified-normal `train_query` data.
- [x] Keep fitted timing tables in checkpoints; evaluation never refits them.
- [x] Preserve every physical row, all available ID bits, bytes, lengths and timestamps.
- [x] Preserve chronological stream state, exact tails and unknown-label masks.
- [x] Forecast current payload from preceding states and current header only.
- [x] Report full-epoch loss totals with separate classification/normal-byte counts.
- [x] Save aggregate and recording-level metrics and complete frame predictions.
- [x] Refresh `last.ckpt` independently of best-score improvement, with SHA sidecars.
- [x] Retain loading of the selected schema-2 and explicit schema-1 baseline checkpoints.
- [x] Remove no-elapsed, normalized-bus, payload delta/XOR and graph-age branches,
  preceding-payload copies and graph-age timestamps from active execution.
- [x] Replace the control/context generators with one candidate workflow.
- [x] Complete A100 verification of the October 31 cleanup; job 8238137 passed.

Each newly prepared standalone candidate uses **three jobs**: one CUDA gate, one fit after a
successful gate, and one completeness report after the fit terminates. Nothing is
submitted by preparation alone:

```bash
python -m scripts.event_quality_suite prepare OUTPUT --seed 43
python -m scripts.event_quality_suite verify OUTPUT
python -m scripts.event_quality_suite submit OUTPUT
python -m scripts.event_quality_suite status OUTPUT
```

Use distinct output directories for repeat seeds. Source snapshots, expanded
configs, reviewed manifests, dependency versions, hashes and submission receipts
are frozen. Existing/partially submitted suites are not silently overwritten or
resubmitted. The report is `candidate-results.json`;
[`scripts/event_suite_report.py`](../../../scripts/event_suite_report.py) also reads the
historical controls/context suite without constructing retired model variants.

The raw-message and causal-state contract is described in
[the event-model reference](../../reference/graph-mamba-events.md). Numeric CAN IDs
are not assumed to have common semantics across vehicles. Reserved target files
remain excluded from development. Source-only transfer and target-normal
adaptation are separate protocols. Missing-message detection needs timer-driven
outputs; an observed-frame classifier cannot emit a score during complete silence.

## 2. What was tested and what worked

### Matched October 30 suite

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-quality-context-20261030T185508Z/`.

All **15 jobs completed with exit code 0**: two CUDA gates, eleven fresh fits and
two reports. Each fit completed 25 validation epochs on exactly 12,758,965 frames:
36,484 positive and 12,722,481 negative. Training contained 8,526,701 labeled
frames, including 178,904 positives, across ten captures; only two captures were
verified normal. DoS supplied 166,791 training positives (93.23%).

The arms share seed 42, chunk length, optimizer-window size, graph capacity and
training exposure. The context baseline reuses the ordinary-BCE one-stream fit.
Best epochs maximize aggregate validation classification AP, choosing the earliest
on ties. Epoch numbers below are one-based. These are exploratory source-validation
results, selected over epochs and arms, not independent-test estimates.

| Tested configuration | Ascend job | Best classification AP | Best epoch | Final AP | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| One stream, ordinary BCE, joint objective | 8217868 | 0.047757 | 10 | 0.018840 | Matched historical baseline |
| One stream, positive-weighted BCE | 8217869 | 0.070588 | 15 | 0.010163 | Retire generator arm |
| Four streams, ordinary BCE | 8217870 | 0.433955 | 23 | 0.406115 | Retire generator arm |
| Four streams, positive-weighted BCE | 8217871 | 0.179478 | 22 | 0.164425 | Retire generator arm |
| One stream, classification only | 8217872 | 0.065888 | 9 | 0.001629 | Retire generator arm |
| Remove elapsed recording time | 8217874 | 0.744381 | 25 | 0.744381 | Retire feature branch |
| Normalize bus interarrival time | 8217875 | 0.805402 | 25 | 0.805402 | Retire feature branch |
| **Normalized per-ID gap** | **8217876** | **0.925671** | **25** | **0.925671** | **Keep as the candidate** |
| Payload delta | 8217877 | 0.148489 | 24 | 0.133621 | Retire feature branch |
| Payload XOR | 8217878 | 0.785281 | 25 | 0.785281 | Retire feature branch |
| Graph-age bias | 8217879 | 0.089398 | 16 | 0.025462 | Retire feature branch |

The positive weight was the training-only negative/positive ratio, 46.6607622.
Weighting and classification-only training were tested on the baseline, **not**
on the winning per-ID model. Their results do not establish that every balanced
objective or payload-loss change would fail on the winner. Context features were
individual interventions; no winning-feature combination was evaluated. Retired
means removed from the maintained path, not scientifically disproven.

The earlier October 16 fit, job 7894453, reached best AP 0.1436 at epoch 20 and
final AP 0.0737. It used a 16,384-event optimizer window and 13,150 total steps.
It is useful historical context, but is not the matched comparator above.

### Winning checkpoint: strengths and remaining failures

| Metric at epoch 25 | Value |
| --- | ---: |
| Classification AP / ROC-AUC | 0.925671 / 0.994256 |
| Precision / recall / F1 at diagnostic threshold 0.5 | 0.898060 / 0.893186 / 0.895616 |
| TP / FP / FN | 32,587 / 3,699 / 3,897 |
| False-positive frame rate at 0.5 | 0.000290745 |
| Payload anomaly AP / ROC-AUC | 0.734425 / 0.995319 |
| Positive-capture macro AP, nine attack recordings | 0.504552 |

The macro AP is the unweighted mean of nine recording APs, excluding the two
zero-positive normal recordings. It is **not** pooled non-DoS AP or a macro score
across seven attack families. DoS accounts for 31,878 / 36,484 validation positives
(87.38%), so aggregate AP can hide weak small groups.

| Validation recording | Positives | Classification AP | Recall at 0.5 | False-positive frames |
| --- | ---: | ---: | ---: | ---: |
| Impala DoS-2 | 25,954 | 0.979127 | 89.20% | 2,158 |
| Silverado DoS-4 | 5,924 | 0.980346 | 99.98% | 403 |
| Impala force-neutral-2 | 492 | 0.778327 | 99.80% | 243 |
| Impala rpm-2 | 374 | 0.309721 | 48.13% | 238 |
| Impala standstill-1 | 2,215 | 0.855627 | 99.95% | 516 |
| Silverado force-neutral-4 | 56 | 0.035643 | 0% | 4 |
| Silverado double-4 | 356 | 0.006380 | 0% | 1 |
| Silverado triple-4 | 941 | 0.593182 | 66.63% | 101 |
| Silverado fuzzing-4 | 172 | 0.002617 | 1.16% | 32 |
| Impala attack-free-1 | 0 | Undefined | Undefined | 0 |
| Silverado attack-free-4 | 0 | Undefined | Undefined | 3 |

All recording metrics use the **same aggregate-AP-selected epoch**, rather than
choosing a separate favorable epoch per recording. AP is undefined on all-normal
captures. False-positive frames are not merged alerts/hour; normal exposure and
an alert rule have not been calibrated.

What the evidence supports:

- Same-ID timing is the strongest tested individual addition on this cohort.
- The payload head is now informative in aggregate. The old baseline's
  below-chance payload AUC no longer describes the selected model.
- Weak Silverado families and RPM need focused work; timing-only success is not
  enough to establish payload-semantic or stealth-attack detection.
- Training is not demonstrably converged: winner AP at epochs 23/24/25 was
  0.9041 / 0.7261 / 0.9257. More epochs are a hypothesis, not an established fix.
- One seed and very few independent captures do not establish stable transfer.

### Correctness, infrastructure and checkpoint audit

| Check | Result and scope |
| --- | --- |
| Original control CUDA gate, 8217866 | Passed; 126 tests, weighted one/four-stream checks and public launcher smoke |
| Original context CUDA gate, 8217867 | Passed; 126 tests, combined-context checks and public launcher smoke |
| Training/report jobs | All eleven fits have 25 epochs and matched coverage; reports 8217873/8217880 complete |
| October 30 experiment-package fix | 125 CPU tests on Pitzer; fit 56868128 and separate checkpoint test 56868130 completed |
| Final-checkpoint regression | Synthetic two-epoch fit/test predictions bitwise equal; `last.ckpt` epoch 1, step 4, despite tied best AP |
| October 31 cleanup | 123 CPU tests pass; 24 compute/CUDA cases deselected; historical schema-1/schema-2 Lightning loading covered |
| Static/package checks after cleanup | Ruff, diff checks, documentation symbols, strict MkDocs and wheel build pass |
| Frozen historical suite | Source/config/dependency hashes verify; current report tooling still reads all arms |
| Cleanup CUDA gate, 8238137 | **Passed**, exit 0 in 3 minutes: 147 tests, bitwise checkpoint parity, bounded source benchmark and public launcher smoke |
| Recording-report follow-ups | 125 CPU tests pass (24 compute/CUDA cases deselected), including 10 focused report/suite tests; saved historical reports regenerate; lint and strict docs pass |

The historical suite used the older frozen callback. Seven `last.ckpt` files are
stale (baseline, both weighted controls, four-stream unweighted, classification
only, delta and graph age). All eleven best-AP checkpoints and their SHA sidecars
verified. The selected file is `checkpoints/epoch=24-step=3300.ckpt`, genuinely
containing the final epoch. Use verified epoch/global-step and explicit best files
when loading historical runs; filename `last` alone is insufficient evidence.

Evidence to preserve under the suite root: `suite.json`, `controls-results.json`,
`context-results.json`, `training-cohort.json`, `training-manifest.json`,
`source-sha256.json`, `artifact-sha256.json`, `dependency-versions.json`,
`working-tree.diff`, gate receipts and complete per-epoch prediction indices.
Do not edit the completed source snapshot to match current code.

Infrastructure receipts:

- `/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/exp-refactor-validation-fixed-20261030T192540Z/validation.json`
  records the successful Pitzer fit/test/checkpoint audit. The preceding failed
  smoke is retained separately as evidence of the original callback defect.
- `/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/id-gap-focus-validation-20261031T190830Z/`
  contains the cleanup snapshot and completed job 8238137. `checkpoint-parity.json`
  verifies bitwise equality for the actual baseline and winner checkpoints against
  frozen execution on A100: fields, headers, both output heads, graph/bus state,
  temporal caches and winner timing buffers. This used six synthetic frames per
  checkpoint across two chunks, not the full validation cohort.
  `gate/correctness.log` records 147 passing tests; `gate/gate.json` is passed,
  and the public smoke manifest is finished. The bounded source benchmark scored
  320 rows; it is correctness evidence, not a production-throughput or quality fit.

## 3. Research findings and what they imply here

These are primary papers or author/publisher material reviewed on October 31.
External benchmark numbers are not comparisons against this project. The proposed
adaptations are engineering hypotheses, with the protocol differences stated.

| Research | Relevant result or mechanism | Application and limit |
| --- | --- | --- |
| [CANet, 2019](https://arxiv.org/html/1906.02492v1) | Separate per-ID recurrent subnetworks combine into a joint traffic state. | Supports learning local histories; its decoded signals, ID-specific weights and reconstruction objective differ from our raw-byte shared-cell proposal. |
| [Temporal Graph Networks, 2020](https://arxiv.org/abs/2006.10637) and [author's architecture description](https://emanuelerossi.co.uk/tgn/) | Event-driven node memory combines with graph operators. | Supports a causal local-memory experiment; generic dynamic-graph results do not establish CAN detection gains. |
| [Decoupling Representation and Classifier, ICLR 2020](https://arxiv.org/abs/1910.09217) | Classifier rebalancing can help long-tailed visual recognition with a frozen representation. | Motivates a cheap frozen-encoder diagnostic before new recurrent architecture; binary CAN attribution and correlated frames differ from multiclass images. |
| [Class-Balanced Loss, CVPR 2019](https://arxiv.org/abs/1901.05555) | Weights use effective sample counts rather than raw inverse counts. | Motivates capped training-group weighting; millions of correlated CAN frames are not independent samples. A single attack/nonattack weight cannot rebalance attack families. |
| [Group DRO, ICLR 2020](https://arxiv.org/abs/1911.08731) | Worst-group optimization needs regularization to generalize in overparameterized models. | Consider only after reviewed groups and simple balance; tiny rare groups and label noise can dominate an unregularized worst-group objective. |
| [Gradient Surgery / PCGrad, NeurIPS 2020](https://papers.nips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) | Addresses conflicting shared-parameter task gradients. | Measure classifier/payload gradient norms and cosine first; different scalar loss magnitudes do not establish interference. |
| [On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Temperature scaling is a simple calibration method. | Calibration is a separate task from learning ranking; it requires separate calibration data here. |
| [ROAD dataset guide, 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879) and [online masquerade benchmark, journal version 2026](https://arxiv.org/abs/2406.13778) | Advanced attacks can preserve nominal timing; attack types, labels and streaming protocols matter. | Keep timing as a strong cue, then test payload/context behavior. Do not relabel existing weak captures as masquerade or infer trusted incident intervals. |
| [MIDS, June 2026 preprint](https://arxiv.org/html/2606.18599v1) | Dual ID/payload streams and bidirectional Mamba target synthesized timing-preserving attacks. | Explore causal payload/context learning; its 100-frame bidirectional windows and evaluation protocol are not immediate per-frame causal inference or zero-shot transfer. |
| [Lightweight temporal and spatial fusion, June 2026](https://www.sciencedirect.com/science/article/pii/S1570870526000909) | Publisher abstract describes per-ID timing plus payload likelihood and precision-oriented AND fusion. | Head complementarity is worth measuring. Requiring a timing alarm would suppress timing-normal payload attacks, so do not adopt AND fusion by default. Abstract reviewed; full text unavailable here. |
| [MSC-IDS, IEEE IoT Journal early access, October 2026](https://ieeexplore.ieee.org/abstract/document/11719585/) | Publisher abstract describes masked payload-image pretraining with limited labels. | Supports investigating label-efficient payload representation learning; image reconstruction/windows do not establish causal forecasting or held-out-vehicle gains. Abstract reviewed; full text unavailable here. |

## 4. Next implementation work, in priority order

### P0. Verify cleanup, diagnose the saved winner and confirm repeatability

- [x] Finish job 8238137 and inspect checkpoint-parity, test and public-smoke artifacts.
- [x] Add per-epoch recording macro AP and a weakest-first recording ranking to
  suite reports. Average only mixed-class recordings with defined finite AP;
  retain all-normal recordings in the underlying metrics. Best/final summaries
  use the existing aggregate-AP epoch selection. This is a reporting change,
  not the full diagnosis below or a model-quality improvement.
  Nine focused report/suite tests passed. Regenerating all eleven historical
  summaries from saved indices reproduced winner macro AP 0.504552; the output
  is `recording-ap-results.json` under the October 30 suite root.
- [x] Compare classifier and payload AP on the three weakest recordings at the
  same selected epoch, with each head's eligible known-row count. Mark payload
  scores as untrained for classification-only arms; different support masks mean
  the AP values are not necessarily measured on identical rows. This does not
  implement score fusion or frame-level disagreement analysis.
  Ten focused report/suite tests passed. `recording-head-results.json` under the
  October 30 suite root records the context comparison: winner payload AP is
  0.007263 on fuzzing, 0.026109 on double and 0.007340 on force-neutral, versus
  classifier AP 0.002617, 0.006380 and 0.035643 respectively. These are diagnostic
  head comparisons, not measured improvements from fusion or retraining.
- [x] Produce a source-only missed-attack report from the saved epoch-25 scores:
  per-recording/per-reviewed-family AP, pooled non-DoS AP, score distributions,
  support/first-seen rates and classifier/payload disagreement.
- [x] Include unknown labels, missing payload support and all evaluated rows in
  coverage accounting; unsupported rows must not disappear from denominators.
- [x] Audit weak captures' reviewed labels, timestamps and timing support before
  inferring a model defect. Do not change labels based on the model's mistakes.
- [ ] Obtain separately trusted incident ground truth and independent confirmation
  captures; these are unavailable in the existing reviewed source contract.
- [x] Freeze a repeat-run recipe with the retained pooled mechanism, source
  exposure, 25-epoch budget and aggregate-AP checkpoint rule.
- [ ] Complete seeds 43 and 44; both are submitted with passed CUDA gates.

#### November 1 focused failure report

[`scripts/event_failure_report.py`](../../../scripts/event_failure_report.py) completes
the diagnosis for Silverado double-4, force-neutral-4 and fuzzing-4, using the
saved pilot predictions and original checkpoint timing buffers. CPU job
**56924611** passed in **1m20s**, with no GPU or neural training. All 12,758,965
validation rows across eleven captures match reviewed source-cache timestamps,
IDs, labels and payload support; all paired arms preserve the payload scores.
The three captures have zero unknown labels; twelve fuzzing positives lack
payload support and remain in budgeted-recall denominators. Seven focused tests
and the **140-test CPU suite** pass. The complete family/non-DoS report and an
independent ground-truth label audit remain unfinished.

Findings change the immediate priority:

- Fuzzing has no matching training capture. **163/172 attack frames use IDs
  absent from that vehicle's normal training capture; 159 are first occurrences.**
  Only twelve have eligible preceding same-ID byte pairs. Per-ID recurrent memory
  has little history to exploit for most of this capture. All 795,285 negative
  frames here have training-normal IDs; an ID-novelty control still needs checking
  on the remaining validation/normal captures before claiming a useful detector.
- Force-neutral has only 32 matching training positives, but **all 56 validation
  positives have timing support and valid payloads**. Vehicle-scoped byte novelty
  occurs on all 56 and disappears under cross-vehicle pooling. This is sensitivity
  evidence, not proof that pooling causes the model failure.
- Double has 296 matching training positives. Its validation positives split
  equally between two IDs; only half have fitted timing support. Payload AP is
  0.026109 versus classifier AP 0.006380, on identical rows.
- At a **0.01% empirical normal-frame FPR budget**, original classifier recall
  is 1.97% / 46.43% / 9.30% on double / force-neutral / fuzzing, with
  414 / 478 / 3,779 false-positive frames inside the corresponding attack captures.
  Payload recall is 0% / 14.29% / 3.49%. At 0.1%, payload improves double recall
  to 44.10% with 2,011 capture false positives, versus classifier 10.39% with
  4,457. There is no uniform fusion benefit. These thresholds use the same
  3,248,139 normal selection-validation frames and are not production calibration.

The November 2 follow-up below evaluates a vehicle-scoped training-normal
ID-novelty control across all source validation captures and a causal same-ID-gap
control on supported known IDs. Continue deferring the per-ID GRU until the
remaining known-ID failure analysis justifies learned local history. Keep the
original candidate and the current preset.

The [dated evidence note](../../empirical-notes/2026-11-01-151725-EST-weak-capture-failures.md)
records interpretation, matched-budget tables, source/clock limits and reproduction.
Machine-readable and generated Markdown reports, source/config/score hashes,
reviewed clock metadata and `artifact-audit.json` are under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-failure-report-20261101T201147Z/`.
All original saved metrics on the focused captures reproduce exactly; the audit
checks coverage, support partitions, disagreement counts and empirical budgets.

#### November 2 causal controls: two distinct, measurable blind spots

[`scripts/event_causal_controls.py`](../../../scripts/event_causal_controls.py) fits
vehicle-scoped ID sets and robust timing tables only on the two verified-normal
training queries. CPU job **56946541** completed in **2m01s**, with no GPU or
neural execution. All **12,758,965 validation rows** align with all three saved
pilot arms; **112 original classifier/payload metric values reproduce exactly**.
Six new tests and the **146-test CPU suite** pass; the cluster gate passed all
13 control/failure-report tests. Per-frame control scores, support/startup masks,
frozen profiles and provenance are saved separately from the selected model.

- The fixed ID-novelty alarm detects **163/172 fuzzing positives (94.77%)**,
  including 159 first occurrences. It produces **zero false-positive frames on
  all 12,722,481 validation negatives**, including both normal captures and
  recording starts. Other attacks use training-normal IDs and receive no novelty
  detections. This establishes a source-cohort blind spot, not future normal-ID
  coverage, a zero-shot detector, or a validated production fusion policy.
- At the **0.01% empirical normal-frame FPR budget**, gap detects **177/356
  double positives (49.72%)**, versus original **7/356 (1.97%)**. Capture false
  positives are 545 versus 414. Gap abstains on 178 positives with insufficient
  sampled timing support; these remain misses. On identical gap-supported rows,
  gap AP is **0.627940**, versus original **0.012035**. The whole-capture
  classifier AP 0.006380 has a different denominator.
- Force-neutral remains weak: gap detects **4/56**, versus classifier **26/56**,
  with 530 versus 478 capture false positives at that budget. All 56 positives
  have local timing support; novelty detects none. More timing alone is not a
  uniform remedy. RPM also retains complementary payload signal: 361/374
  payload detections versus classifier 201/374 and gap 139/374, with capture
  false positives 619/260/189 respectively.
- Gap AP is 0.781547 on 12,713,206 supported known rows (36,141 positives).
  Original AP remains 0.925671 on all known rows (36,484 positives). Support
  differs, so these are not a matched aggregate ranking comparison. The report
  supplies identical-row comparisons within each capture's gap-support stratum.
  At 0.01%, gap and neural heads each use 324 normal-validation false positives;
  the binary novelty score uses none because ties cannot spend a continuous budget.

The payload follow-up below completes the smoothed vehicle-scoped byte-transition
control with sparse-history backoff. Compare timing scope and clipping on
identical supported rows before attributing double's gap advantage to new
recurrent capacity or proposing a normalization change. Local control tables and
the model's pooled checkpoint tables differ; these experiments do not isolate
that cause. Complete reviewed-family/non-DoS reporting and independent
confirmation/calibration grouping before promoting a hybrid or another neural
architecture.

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-causal-controls-20261102T173642Z/`.
`analysis/report.json`, `analysis/report.md` and `analysis/controls-*.npz`
retain results and all frame scores/masks. The
[dated note](../../empirical-notes/2026-11-02-causal-source-controls.md) records
matched-denominator comparisons, protocol limits and reproduction.

#### November 2 payload controls: history helps ranking, weak captures remain

[`scripts/event_payload_control.py`](../../../scripts/event_payload_control.py) adds
vehicle/ID/position-scoped marginal and preceding-byte conditional distributions,
enabled by `scripts.event_causal_controls --payload-transition`. Marginal counts
have uniform prior mass one; transition counts blend toward the marginal with
prior mass 32. These values were fixed before evaluation. Both controls require
normal-training support for every valid current byte position, share the same
scored rows and report mean byte NLL. Missing preceding positions and unseen
contexts use the marginal. Query observations advance history but never counts.

CPU job **56946799** completed in **4m33s**, including **152 passing CPU tests**
(24 compute/CUDA cases deselected), the full validation comparison and the
artifact audit. It fits 19,765,954 normal training bytes and 19,764,995 preceding
byte pairs, preserving 858,925 sparse transition states. All 12,758,965 physical
validation rows align; all earlier classifier/payload/ID/gap metrics and budgets
reproduce exactly, including the 112 original classifier/payload metric values.
There is no GPU or neural execution.

| Validation capture | Marginal AP | Transition AP | Original classifier AP | Neural payload AP |
| --- | ---: | ---: | ---: | ---: |
| Impala force-neutral-2 | 0.722467 | 0.921582 | 0.778327 | 0.729704 |
| Impala rpm-2 | 0.072947 | 0.515462 | 0.309721 | 0.455335 |
| Silverado force-neutral-4 | 0.000345 | 0.003559 | 0.035643 | 0.007340 |
| Silverado double-4 | 0.006186 | 0.007894 | 0.006380 | 0.026109 |

These four captures have identical support for all four columns. Transition
history adds useful ranking beyond frequencies on some captures but does not
repair the weak Silverado pair. On exactly matched full control support,
aggregate AP increases from 0.019949 to 0.026972 and recording macro AP from
0.284132 to 0.430540. These controls remain poor aggregate detectors; their
12,758,798 supported rows exclude 167 fuzzing positives. Do not compare those
aggregate APs directly with the full-support classifier as if coverage matched.

At the **0.01% allowed empirical normal-frame FPR**, tied scores leave most of
the 324-frame allowance unused: marginal achieves **zero** normal FP and
transition **two**, versus 324 for the neural heads. Neither byte control detects
any force-neutral-4 or double-4 positive at this allowance. At 0.1%, achieved
normal FP are 3,066 and 3,088 (allowance 3,248), but those captures still have zero
detections and 2,710/11,425 capture FP. Improved AP does not establish useful
recall at the current pooled operating points.

The byte controls support only **5/172 fuzzing positives**, versus 9 on known
IDs and 160 with neural payload support. Transition AP 0.320196 versus marginal
0.000298 on these five positives is not a whole-fuzzing result. Original and
neural payload AP on exactly those rows are 0.062864 and 0.091614. The existing
ID-novelty control remains the relevant diagnosis for most fuzzing positives.

The following scope/tail diagnosis completes the per-ID score-scale and
common-row clipping checks. Keep calibration/confirmation grouping separate from
this reused selection cohort. These simple one-byte conditional controls do not
establish that a GRU will fix force-neutral or double, nor rule out richer
multibyte/longer-history learning. Retain the selected model and avoid automatic
fusion or a larger fit from this result alone.

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-payload-controls-20261102T175023Z/`.
`analysis/report.json`, `analysis/report.md`, eleven control-score archives,
two sparse count archives and `artifact-audit.json` retain the complete evidence.
The [dated note](../../empirical-notes/2026-11-02-payload-transition-controls.md)
records formulas, coverage, all capture APs, operating-point limits and reproduction.

#### November 2 score diagnosis: scope matters; clipping is not the weak-attack cause

[`scripts/event_score_diagnostics.py`](../../../scripts/event_score_diagnostics.py)
completes both follow-ups using frozen payload profiles/scores and checkpoint
timing buffers. CPU job **56958144** passed in **3m27s**, including **160 CPU
tests** (24 compute/CUDA cases deselected), full-cohort diagnosis and artifact
audit. All 12,758,965 validation rows align, and native local-gap predictions
reproduce exactly. Four timing arms compare identical common-support rows;
only table scope and the inference upper clamp vary. Fitted scales/centers/IQRs
remain fixed. All 97 scored pooled-ID tables reproduce the checkpoint exactly.
One unscored fallback IQR differs by two float64 ULP (1.11e-16); predictions
retain the checkpoint buffers and the report records the bounded difference.

- **The 0.01% payload budget is blocked by a concrete normal-coverage gap.**
  Silverado ID `0x1A3` has 26,625 normal training frames, all with byte `0x80`.
  Its reviewed-normal validation capture contains 614 frames with byte `0x00`,
  absent from training. Their marginal NLL is exactly 15.734821. Including this
  tie would cause 614 normal FP, above the 324 allowance. The transition tie
  contains 613 of them; including it adds to two existing FP for 615 total.
  Thus neither randomized tie breaking nor a finer quantile is the missing fix.
  This is an observed source-profile coverage difference, not an independently
  decoded operating-mode explanation or permission to update profiles on query.
- At 0.1%, marginal is blocked by **1,072 normal `0x1ED` frames** (4,138 FP if
  included versus 3,248 allowed); transition is blocked by **195 `0x185`
  frames** (3,283 versus 3,248). Every boundary group has a current byte value
  absent from normal training. All these groups belong to Silverado's normal
  validation capture. Per-ID training scores are explicitly in-sample diagnostics.
- **On identical double support**, local-clipped AP is **0.627940**, pooled-
  clipped AP **0.019165**, and classifier AP **0.012035**. The 178 supported
  positives are ID `0x34A`; the other 178 positives (`0x140`) remain unsupported
  in both timing scopes and stay in budgeted recall denominators. For `0x34A`,
  pooling widens fitted log-gap IQR from 0.003785 (Silverado) to 0.024595,
  approximately 6.5x, shrinking median signed positive deviation from -123.89
  to -19.02. At the 0.01% allowance, local timing detects 177/356 with 545 capture
  FP, pooled detects zero with 1,113, and classifier detects seven with 414.
  Achieved normal FP are 324 local/classifier and 323 pooled.
- **Unclipping does not change any of the 36,141 scored positive timing scores.**
  None of their gaps hits the upper clamp. Releasing it changes background
  scores and lowers local aggregate AP from 0.781547 to 0.776642; pooled AP falls
  from 0.336719 to 0.332754. Scope has a large control-level effect; removing the
  upper clamp is not supported as the next change. Force-neutral remains weak
  under both scopes, so scope alone is not a demonstrated universal remedy.

**Next model experiment: one opt-in vehicle-scoped timing-normalizer ablation,
retaining the current clip, raw fields and objectives.** Define the data/checkpoint
contract and fallback for vehicles without an approved profile first; vehicle
metadata selects a normalizer, not a learned vehicle embedding. Do not refit from
validation or live query traffic, silently replace checkpoint buffers, or claim
target-normal adaptation as zero-shot transfer. Preserve the existing preset and
verified checkpoint. Freeze the matched source-only recipe and confirmation/
calibration grouping before new full fits; repeated seeds remain required before
promotion. More reviewed normal modes are a data priority, independent of whether
a future architecture learns longer history.

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-diagnostics-20261102T230013Z/`.
`analysis/report.json`, `analysis/report.md`, eleven timing score archives and
`artifact-audit.json` retain the proof. The
[dated note](../../empirical-notes/2026-11-02-score-tail-timing-scope.md) records
scope/clipping tables, byte-level tie explanations, floating-point audit limits
and the retained initial failed whole-table exact check.

#### Vehicle-scope neural ablation: complete; retain the pooled default

The opt-in preset is
[`configs/experiments/graph_mamba_events_vehicle_scope_source.yml`](../../../configs/experiments/graph_mamba_events_vehicle_scope_source.yml).
Model schema 3 adds `timing_scope: vehicle` while keeping representation schema 2,
all 51 observation/35 header fields, clipping, parameter dimensions and objectives.
Only verified-normal training queries fit the bank. Known vehicles use local
per-ID tables and their own pooled-gap fallback for sparse IDs; unprofiled vehicles
use the original pooled lookup. Explicit vehicle metadata selects statistics,
never a learned embedding. Stream state binds the vehicle. Checkpoints serialize
the UTF-8 vocabulary, namespaced keys, tables and vocabulary digest; schema 1/2
remain pooled and cross-schema resume fails explicitly.

The current full CPU suite passes **172 tests** (28 compute/CUDA cases deselected).
CPU job **56961192** passed eleven focused/resume cases, including exact optimizer/
RNG resume for both scopes. A real-source feature audit checks **1,888 rows across
all 21 query recordings**, including starts, first positive neighborhoods and
tails: NumPy versus model timing-feature error is **zero**, with **97 pooled**
versus **130 namespaced vehicle-ID tables**. Unknown-vehicle fields exactly match
the pooled model. Clipping and raw-field widths remain unchanged.

Matched seed-42 fresh fits are frozen under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-vehicle-scope-pair-20261103T014859Z/`.
`protocol.json` verifies identical source, cohort and budget, with only scope/
checkpoint schema differing. The original reviewed sessions and selection roles
are retained. Calibration and confirmation sets are explicitly empty/unavailable;
reference-role captures remain excluded. This is an exploratory paired source
comparison, not an independent confirmation or a default-preset promotion.

| Arm | CUDA gate | Fresh 25-epoch fit | Completeness report |
| --- | --- | --- | --- |
| Pooled schema 2 | 8277819 | 8277820 | 8277821 |
| Vehicle schema 3 | 8277822 | 8277823 | 8277824 |

All seven jobs completed with exit code 0. Both gates passed **196 tests**,
official/reference outputs, caches and gradients, bounded source checks and the
public launcher smoke. Both fits completed 25 epochs with identical coverage.
Pair report **8277990** writes `pair-results.json` / `pair-results.md`, with
selected/final checkpoint SHA checks and selected-score hashes verified.

| Fresh seed-42 arm | Best classification AP | Recording macro AP | Best epoch | Final AP | Payload AP at selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | **0.947571** | **0.482980** | 24 | **0.940211** | **0.889674** |
| Vehicle | 0.925308 | 0.479462 | 24 | 0.890666 | 0.607918 |

Scoped double AP improves **0.044160 -> 0.318883**, but force-neutral-4 falls
**0.174780 -> 0.007341**, with declines on seven of nine attack recordings.
Diagnostic threshold-0.5 total FP is 3,747 pooled versus 4,300 scoped; both have
zero FP on the two normal captures. This does not measure independent calibrated
alert rates. Scope alone fails to improve the overall paired result. Keep it
experimental; retain the selected pooled preset and do not promote these
single-seed source-validation checkpoints automatically.

A final public-path audit found that component construction refitted normalizers
before Lightning restored a checkpoint. The built-in checkpoint resume/test path
now binds source provenance without fitting, then restores the saved buffers.
This applies to both scopes and leaves fresh-fit execution unchanged. CPU job
**56961776** passed **15 checkpoint/stream/resume cases**, including actual public
Lightning test execution with both fitter functions disabled. This loading-only
correction is preserved in a separate post-fit snapshot and does not change the
frozen learning runs.

Next, confirm the retained pooled mechanism with repeat seeds 43/44 and complete
source grouping/ground-truth audits before another architecture change. The new
pooled AP differs from the historical winner from an older frozen execution;
that is not an independently confirmed architecture improvement or a controlled
estimate of seed variability. Use the fresh paired control for this comparison.
The
[implementation note](../../empirical-notes/2026-11-02-vehicle-normalizer-ablation.md)
records contracts, tests and reproduction. Keep the selected schema-2 checkpoint
until repeat seeds and independent confirmation warrant change.

#### November 3 pooled repeats and full source reporting

Fresh pooled seed-43/44 suites are prepared and submitted under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-pooled-repeat-20261103T165736Z/`.
Preparation **56977286** verified expanded configs, exact reviewed manifests and
cohort counts against the fresh paired seed-42 pooled control. Both new CUDA
gates passed **200 tests**. Fits **8290196/8290199** and completeness reports
**8290197/8290200** are pending; comparison **8290269** will automatically compare
seeds 42/43/44 after both reports. No repeat learning result is available yet.
Scheduler accounting rechecked November 3 at **18:04 UTC** confirms the completed
gates and pending fit/report/comparison jobs.

The maintained saved-score reporter, `scripts/event_repeat_report.py`, reproduces
all fresh seed-42 aggregate/recording metrics and adds explicit reviewed-family,
non-DoS, common-support, score-distribution and head-disagreement summaries.
CPU job **56977390** passed **178 CPU tests** (28 deselected). Fresh seed-42
classification AP is **0.596181 non-DoS**, **0.453319 family macro** and
**0.482980 recording macro**, at the same selected epoch 24. Non-DoS excludes
whole DoS captures and retains normal exposure; its 11,758,892 frames contain
4,606 positives. This report does not change checkpoint selection.

The source metadata recheck matches 25 source records in 21 existing capture
groups. CPU job **56977435** passed the full pinned-upstream/clock-repair re-audit
for all 21 source queries: 38 upstream files match their pinned identities and
hashes, and all recorded clock repairs reproduce exactly. Final CPU job
**56977789** passed **179 tests** (28 deselected), including seven focused
report/provenance cases. Curator/replay-label correspondence is verified;
separately trusted incident labels remain unavailable.
CPU job **56977454** completed the all-nine-recording historical saved-winner
report, verifying all 12,758,965 prediction rows and reproducing aggregate and
recording metrics. Historical non-DoS AP is **0.598165**, versus **0.596181** for
the fresh pooled control; historical family macro AP is **0.495885**, versus
**0.453319** fresh. A higher fresh aggregate AP does not establish broad gains.
The executions differ, so these are descriptive comparisons, not controlled
seed repeats or an isolated architecture result. Missing upstream files
from older directories are recovered into the new evidence root with strict
commit/content identity; no historical snapshot is edited. Independent incident
ground truth and confirmation/calibration captures remain unavailable.
The [dated note](../../empirical-notes/2026-11-03-pooled-repeatability.md) records
the active jobs, completed baseline metrics, evidence destinations and limits.

Use `graphids.evaluation.iter_score_chunks` and the packed indices for diagnosis;
never read reserved target recordings. Any thresholds swept on the existing
selection scores are diagnostics. Do not use them to certify final operating
points. Report variability by independent capture/session and by seed; an IID
frame bootstrap would exaggerate certainty. Two source vehicles cannot support a
strong population-wide cross-vehicle claim.

The current validation cohort has already selected architecture and epochs.
Reserve new independent confirmation captures before reporting a final improvement.
Add positive-capture macro AP and reviewed-family results to reporting first,
without silently changing the historical aggregate-AP checkpoint selection rule.

#### November 4 full-duration fit and frozen-checkpoint gradient audit

The fresh pooled seed-42 fit **8319842** completed all **100 epochs / 13,200
optimizer steps** on one A100 in **1h22m25s**. Gate **8319841**, completeness
report **8319843** and source diagnostics **8319844** also completed with exit
code zero. All epochs retain 8,526,701 training frames and 12,758,965 validation
frames. Selected and final checkpoint hashes verify.

| Metric | Selected epoch 81 | Final epoch 100 |
| --- | ---: | ---: |
| Classification AP | 0.978104 | 0.675660 |
| Recording macro AP | 0.556122 | 0.524923 |
| Payload anomaly AP | 0.015938 | 0.015955 |
| Classification recall at diagnostic threshold 0.5 | 0.968671 | 0.254248 |

The selected checkpoint's non-DoS AP is 0.719317 and family macro AP is 0.537387.
Weak families remain: double AP 0.023757, RPM 0.214021 and random-ID fuzzing
0.001805. Classification AP at epochs 80/81/82 is
**0.463501 / 0.978104 / 0.605818**. Payload AP peaks at **0.656503 in epoch 28**;
selecting the best classifier epoch does not preserve the best anomaly ranking.
These are reused source-selection results from one long fit, not independent
confirmation or a controlled improvement over the earlier 25-epoch executions.

Fit evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-full-training-20261104T191449Z/training/`.
`candidate-results.json` retains the full learning curve, while
`diagnostics/repeat-results.json` retains family/support/decision diagnostics.
The selected file is `checkpoints/epoch=80-step=10692.ckpt` (zero-based epoch 80),
SHA256 `953b18e0152094ffbe7cac1e86cca171dc6a3422f26e18f54cb292986aa98d54`.

The subsequent read-only gradient audit, **Ascend 8321637**, completed on an
A100 PCIe 40 GB with exit code zero in **1m58s**. It measures 28 selected optimizer
windows per checkpoint under two diagnostic dropout seeds, 42/43. These seeds
are repeated forward-pass randomness, not independently trained models. Each
pass replays all 8,526,701 training frames with complete causal prefixes,
production chunk/window sizes, detached boundary states and training-mode
dropout; no optimizer runs and all checkpoint weights/buffers remain unchanged.
No validation or target recordings are opened by this gradient probe.

Window selection takes the first, middle, last and most-positive window touching
each training recording, then deduplicates. Six selected windows have payload
targets, yielding twelve joint-loss observations per checkpoint. Gradients use
the actual separate optimizer-window denominators and configured payload weight
1. Shared-layer comparisons include `input_proj`, `norms` and `temporal`, excluding
the private graph/classifier/payload readouts. The decomposition into the two
objectives passes a synthetic joint-gradient comparison, masking and zero-vector
checks before probing the official CUDA model.

| Gradient measurement | Epoch 81 | Epoch 100 |
| --- | ---: | ---: |
| Negative shared-gradient cosine, joint-loss observations | 0/12 | 6/12 |
| Median shared-gradient cosine | 0.167029 | -0.016227 |
| Median weighted payload/classifier shared-gradient norm ratio | 37,289 | 82,144 |
| Minimum global gradient clipping scale | 0.002476 | 0.000977 |

The classifier loss is already tiny on these predominantly normal windows, which
inflates the norm ratio. Different scalar loss magnitudes or this ratio alone do
not prescribe a new loss weight. Negative cosine establishes local directional
conflict in sampled final-checkpoint gradients; these frozen probes do not
recover historical optimizer gradients or prove the cause of the AP swings.
Clipping scales describe raw gradients, not AdamW parameter-update ratios.

The exact single-stream schedule has **47 payload-active and 85 classifier-only
updates per epoch**, with the last payload-active window at **48/132**. The final
**84 consecutive updates** therefore change the shared encoder without a normal
payload objective. Loss imbalance and sequential representation drift are
credible follow-ups. A controlled scheduling experiment should distribute the
same normal exposure throughout the epoch, preserve every recording's chronology,
coverage and update budget, and log gradients during actual optimization. Do not
install PCGrad, new loss weights or a larger model from this probe alone.

The existing anomaly component is the normal-only categorical byte predictor,
sharing the temporal encoder with classification. Mean valid-byte NLL is saved
separately from classifier probability. There is **no active fusion/fallback
decision**, and checkpoint selection uses classifier AP only. At the saved
0.01% empirical normal-frame FPR budget, selected-epoch payload scores add **zero
extra true positives** beyond classification on double, RPM, fuzzing and
Silverado gear. Payload detects two fuzzing positives already detected by the
classifier, and none on the other three captures. These are reused selection
thresholds, not calibrated alert rates or an evaluated fused detector. The
ID-novelty and timing controls also remain diagnostic, not installed fallbacks.

Gradient evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-gradient-audit-20261104T212625Z/`.
It retains the standalone `probe.py`, `probe.log`, frozen `source/` snapshot with
provenance, complete per-window `report.json` and compact `summary.json`.
Report SHA256: `8ff1246b4381e0d589b3c021dc248f43228e9bffb73175df35835133ea0adfc2`.
The audit changes no training recipe, checkpoint or production detector.

#### November 5 matched scheduling pair: implemented and submitted

The next experiment isolates recording scheduling on the unchanged pooled
schema-2 model. The control retains original recording order; treatment orders
chronological chunks by midpoint progress through their independent recordings.
Both use seed 42, ordinary BCE, payload weight 1, one stream, 100 epochs and the
same source cohort, architecture, initialization recipe and optimizer settings.

Crucially, every treatment chunk retains the **classification and payload loss
denominators of its original control optimizer window**. This preserves every
frame's cumulative objective weight while distributing normal exposure, rather
than increasing the payload objective merely by making it active more often.
The control's chunk boundaries and number of chunks in every optimizer window
also remain fixed. State is separate per recording and chronology is preserved;
no frames are replayed, padded, dropped or relabeled.

The preparation audit verifies both arms have **8,526,701 frames, 526 chunks and
132 optimizer updates per epoch**, with identical per-recording coverage and
canonical per-chunk weight hash
`9b6b21e25a4db016fe3db0190cd34ddba04ab1a72bb76317ef12a489f2782dfe`.

| Schedule property | Recording control | Interleaved treatment |
| --- | ---: | ---: |
| Payload-active updates per epoch | 47 | 125 |
| Longest classifier-only streak | 84 | 1 |
| Classifier-only tail | 84 | 0 |

Both presets enable observational gradient logging: every update records losses,
target counts and the global norm/clipping scale; every eighth window and the
last window additionally record separately normalized shared-task gradients.
Logs include chunk identities and original denominators. Initial model/fitted
buffer hashes are saved for comparison. Full classifier-AP and payload-AP winners
are saved separately; classifier selection remains maximum aggregate AP with
earliest tie. No fusion or optimizer/loss-weight intervention is introduced.

Cardinal preparation **16191148** passed **143 CPU tests** (15 CUDA cases
deselected), including unchanged logging updates/optimizer/RNG, interleaved exact
resume, worker delivery, full/tail chunk coverage and frozen-model weighted-loss
and gradient equivalence. Ruff, formatting, documentation lint and strict build
pass. Each frozen CUDA gate runs the full suite and the public Ray smoke using
the selected callbacks and schedule; fits depend on successful gates.

While the study gates waited for priority, independent debug verification
**Ascend 8341004** completed with exit code zero in **3m26s**: all **158 tests**,
including the official-CUDA gradient logging regression, passed. The bounded
source output/cache/gradient comparison and public Ray smoke with interleaving,
gradient logging and both checkpoint callbacks also passed. Its receipts are
under `validation/cuda-debug/`; it does not replace either study gate dependency.

| Arm | CUDA gate | 100-epoch fit | Completeness report |
| --- | --- | --- | --- |
| Recording | 8340984 | 8340985 | 8340986 |
| Interleaved | 8340987 | 8340988 | 8340989 |

Comparison **8340990** depends on both completeness reports. It verifies identical
initial states, complete optimizer-step gradient logs, selected/final prediction
coverage and source identities, plus the separate payload checkpoint. It reports
family, non-DoS and recording AP at each arm's aggregate-selected epoch, full
learning curves and last-20-epoch stability. The source-selection cohort is reused;
this single-seed experiment makes no independent confirmation or promotion claim.
Scheduler state at submission: gates pending, fits/reports/comparison dependency
pending. No learning result is available yet.

Presets: `configs/experiments/graph_mamba_events_schedule_recording.yml` and
`graph_mamba_events_schedule_interleaved.yml`. Maintained orchestration:
`scripts/event_schedule_pair.py` (`prepare`, `submit`, `report`). Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-schedule-pair-20261105T055059Z/`.
It retains `protocol.json`, `schedule-audit.json`, `pair.json`, CPU validation and
both frozen source/config/dependency snapshots. Final results are written to
`comparison-results.json`; failures remain explicit rather than yielding a
complete comparison.

#### November 5 launcher correction and fresh scheduling retry

The original fits **8340985/8340988** failed before completing an epoch. Their
`ray_JOB/head.log` files show Slurm rejecting the `srun` CPU binding as outside
the allocated CPU set. Ray never started; the driver subsequently timed out
connecting to GCS. Both arm reports and the pair comparison correctly remain
incomplete. The original evidence root and frozen snapshots are preserved.

The maintained launcher now passes `srun --cpu-bind=none` and checks Ray
readiness for up to 120 seconds. An exited startup prints its head log and
fails immediately; a live but unresponsive startup also fails with its log.
Two shell execution regressions cover successful startup and a failed Slurm
step that must never launch training. Cardinal **16200609** passed **134 CPU
tests**, with 26 CUDA/allocation cases deselected, then prepared the fresh pair.
Ruff, formatting, diff checks and documentation lint pass.

Retry evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-schedule-retry-20261105T171640Z/`.
Both expanded experimental configs, reviewed manifests and complete schedule
audits match the original pair after accounting for manifest relocation.
Frame coverage, per-chunk objective weights, seed and optimizer budgets remain
identical. `retry.json` records the failed predecessor and correction.

| Arm | CUDA gate | 100-epoch fit | Completeness report |
| --- | --- | --- | --- |
| Recording | 8347258 | 8347259 | 8347260 |
| Interleaved | 8347261 | 8347262 | 8347263 |

Comparison **8347264** depends on both completeness reports. Additional
debug-nextgen job **8347267** exercises the actual generated Slurm/Ray launcher
on a tiny synthetic epoch with the selected callbacks and interleaving, using
the same requested CPU/memory resources as the full fits. At submission all
jobs were pending. The actual launcher smoke **8347267** subsequently completed
with exit **0:0** in **47 seconds** on A100 node **a0138**. It trained/scored all
three synthetic frames, recorded the optimizer-step gradient observation and
saved verified classification/last/payload checkpoint SHA sidecars.
`validation/launcher-smoke/result.json` retains the audit. The two full-study
gates remain pending scheduler priority; fits and reports retain their gate
dependencies. No retry model-quality result is available yet.

#### November 5 execution and study consolidation

New launches execute Lightning directly in the Slurm allocation. Ray startup,
ports, distributed wrappers, reporting callbacks and the Ray dependency were
removed from the active runner. The submitted historical studies retain their
frozen sources and installed environment. Model/data/checkpoint contracts and
the training objectives remain the same.

New scheduling studies freeze one shared source snapshot and submit four jobs:
one shared CUDA gate (tests once, bounded checks and smoke fits for both configs),
two fits after that gate and one CPU-only completeness/comparison report
after both fits terminate. Each arm retains separate outputs and links to the
common source/provenance and gate result. Per-job submission receipts survive
partial submission; independently submitting an arm of a shared study is rejected.

Preparation preserves YAML model/data/trainer/callback settings and the YAML
seed unless explicitly overridden. It relocates the reviewed manifest and binds
source/output identity. Custom scheduling presets can be passed with
`--recording-preset` and `--interleaved-preset` during preparation.

Final CPU validation **16201666** passed **136 tests**, with 27 allocation/CUDA
cases deselected. Ruff, documentation lint, strict documentation build, locked
dependency verification and wheel build pass.
Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/pipeline-consolidation-20261105T181324Z/`.

Actual four-job two-epoch integration completed successfully: shared gate
**8348360** passed **163 tests**, bounded official-CUDA output/cache/gradient
checks and public launcher smoke fits for both schedules; fits **8348361/8348362**
completed two epochs each; CPU report **8348363** completed with no GPU allocation.
The synthetic cohort has 20 training and nine validation frames across two
vehicles, normal/attack training captures and normal/attack validation exposure.
`end-to-end-study/comparison-results.json` is complete, verifies identical fitted
initial states and audits all ten optimizer-window gradient observations per arm,
selected/final predictions and both classifier/payload checkpoints.

The runtime check now imports Torch before its linked CUDA extensions. A fresh
process regression covers the direct-launch import order previously supplied by
Ray. Source-snapshot tests create their own miniature Git repository so the full
gate also works from a Git-free frozen checkout. Gate/report resource cluster,
partition and account come from the experiment resources. The report remains
CPU-only on the fits' cluster: a development probe showed that Cardinal dropped
dependencies referring to Ascend job IDs. Earlier failed/cancelled validation
attempts remain separate evidence and do not replace the completed integration.

The saved two-epoch execution audit has bitwise-identical initial model/fitted
buffer hashes across Ray, direct runs and the direct repeat. Ray-to-direct frame
score differences are at most **4.47e-8**, versus **8.94e-8** for the direct
repeat; saved classification/payload metrics are identical. Trained tensors are
not bitwise identical: maximum model difference is **5.31e-6** across backends,
versus **4.46e-6** for the direct repeat. Resume from Ray and direct checkpoints
preserves the saved RNG states and metrics, with similarly small numerical
differences. Fresh Ray/direct CPU Torch RNG states differ; their CUDA RNG states
match. `numerical-audit/inventory.json` retains all comparisons. These bounded
checks do not prove equal full-cohort trajectories or a detector-quality gain;
historical and direct runs must not be pooled as controlled seed repeats.

The pending seven-job Ray study was replaced only after full configuration,
manifest and schedule-weight comparisons passed. All seven predecessor jobs
were pending, held during replacement submission and then cancelled; original
frozen evidence remains intact. The fresh full study is
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-schedule-direct-20261105T183632Z/`.
Shared gate **8348441**, 100-epoch recording/interleaved fits **8348442/8348443**
and CPU comparison **8348444** are submitted with explicit dependencies.
`replacement.json` records identical scientific recipes, source manifests,
coverage and per-chunk objective weights; only execution and output identity
change. No full retry learning result is available yet.

**Next session's first task:** inspect this existing four-job study and determine
whether interleaving improves weak-group detection and training stability versus
the recording-order control. The core architecture has already been retained;
neither schedule has earned selection yet. Interleaving is a motivated hypothesis,
not a demonstrated winner or a higher-capacity model. Start with the job IDs,
result files and comparison checklist in [NEXT_STEPS.md](../../../NEXT_STEPS.md), without
submitting another copy of the experiment.

#### November 6 completed scheduling results and training controls

The direct scheduling study is complete. Gate **8348441**, recording fit
**8348442**, interleaved fit **8348443** and comparison **8348444** all exited
successfully. Both fits completed 100 epochs and 13,200 updates. This supersedes
the pending status and next-session instruction above.

Recording/interleaved selected classifier AP is **0.980453/0.975507**; non-DoS AP
is **0.613016/0.739008** and family macro AP **0.511287/0.506326**. Interleaving
improves gear/standstill but regresses double/RPM. Final classifier AP falls to
**0.068690/0.276460**. The highest payload AP over all epochs is actually higher
in recording (**0.854781**, epoch 24) than interleaving (**0.838438**, epoch 37).
Sampled joint-window conflict rates remain about 47.4%; clipping occurs on
38.568% versus 83.992% of updates. Neither schedule is promoted.

The [dated findings and implementation sequence](../../empirical-notes/2026-11-06-training-stability-and-task-sharing.md)
records complete metrics, state-staleness hypotheses, detector complementarity,
research and experimental decision criteria. The first implementation provides:

- Matched constant-1e-4 scheduling presets, preserving the existing architecture,
  exposure, chunk weights, callbacks and 100-epoch budget.
- Independent objective controls through `classification_weight` (default 1)
  and the existing `payload_weight`. Disabled private branches receive no
  backward/AdamW updates. Windows without active targets preserve coverage but
  skip momentum/weight decay and log `optimizer_update: false`.
- Classifier-only and payload-only presets with the correct checkpoint monitor;
  suite reports select and rank by the trained head and label disabled heads.
  Historical model configs default classification weight to 1 on restore.
- Scheduling reports with clipping summaries, best payload AP/epoch and median
  adjacent-epoch classifier-AP change.

Next compare both schedules at 1e-4, then independent objectives using the screened
recipe. Partial encoder separation, causal state refresh, GradNorm/PCGrad,
fusion/calibration and family-sensitive checkpoint selection remain subsequent
interventions. At the capacity check, the shared filesystem had **114 GiB** free;
preparing the full pair requires about **139 GiB** including the storage guard.
No existing evidence is deleted to make room.

Validation is complete: Cardinal **16228514** exited 0 in 1m30s with **154 CPU
tests**, documentation lint and strict documentation build passing. Ascend
**8367756** passed **171 tests**, including official-CUDA independent-objective
resume/empty-window checks, then bounded output/cache/gradient equivalence and
public-launch smoke fits for all four presets. Ruff and changed-file formatting
pass. Evidence, frozen source, all four benchmark/smoke receipts and
`implementation.json` are under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-training-controls-20261106T150343Z/`.
The CUDA gate says `passed`; no new full learning fits were submitted because
the existing storage guard cannot be met at the checked capacity.

#### November 6 prediction storage efficiency

The new lower-learning-rate presets enable `RetainSelectedEventScores`: retain
all epoch metric/coverage/provenance indices and exact prediction files for the
classifier winner, payload winner and latest epoch. Earliest ties match the
checkpoint callbacks. Inactive heads do not retain an extra winner. Original
presets and historical evidence are unchanged.

The preparation guards now use the enabled retention policy. The full pair needs
at most four raw epoch files per arm during evaluation, rather than 100 retained
epochs: **4.56 GiB peak raw predictions**, **7.48 GiB with headroom/allowance**,
and at most 3.42 GiB after cleanup. This supersedes the 139 GiB requirement above
for the new presets. It is a disk optimization; GPU memory and score precision
are unchanged. Epoch summaries still contain the full learning curves, while
arbitrary retrospective frame analyses of retired epochs require all-history
retention. The repeat report accepts explicit retirement only in configured runs
and continues to require selected/final predictions.

Retention validation passed: Cardinal **16228630** ran **158 CPU tests**; Ascend
gate **8368009** ran **176 tests** and both public/bounded checks. Five-epoch
synthetic fits **8368010/8368011** and final comparison **8368012** completed with
exit code zero, identical initial states and exactly reproduced selected metrics.
Each arm keeps five epoch summaries but only two complete score binaries. Strict
documentation build, documentation lint and Ruff pass.

Evidence and receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-retention-20261106T151541Z/`.
Its `full-study/` contains the newly frozen 100-epoch seed-42 lower-learning-rate
pair, prepared by Cardinal **16228635**. Ascend gate **8368161**, recording fit
**8368162**, interleaved fit **8368163** and comparison **8368164** are submitted.
Fits depend on successful completion of their shared gate. The storage blocker
is resolved for these presets; new learning results remain pending.

### P1. Establish how much timing and payload scores explain without new architecture

- [x] Fit a lightweight same-ID-gap detector on verified-normal training data,
  with declared support and fallback; compare on identical saved-score cohorts.
  November 2 control uses vehicle-local tables, 32 sampled pairs per ID, frozen
  training clipping and explicit abstention for first/unsupported occurrences.
  All frames remain in budget denominators; matched-support neural AP is reported.
- [x] Fit a smoothed per-ID/byte-position categorical transition baseline with
  backoff for sparse transitions. Preserve byte-validity and preceding-only access.
  November 2 paired marginal/transition controls share full-byte support, retain
  unsupported frames in budget denominators and preserve all sparse counts.
- [ ] Evaluate the existing classifier and payload head separately, including
  non-DoS and weak groups, before fitting a combination.

These are diagnostic controls, not a restoration of retired neural feature flags.
A neural architecture should demonstrate incremental value over simple causal
controls. Keep vehicle-scoped and source-transferable ID assumptions explicit;
identical numeric IDs across vehicles are not ground-truth semantic matches.

### P2. Reduce recording/family dominance before enlarging the model

The **paired frozen-encoder head experiment** is implemented in
[`scripts/event_classifier_pilot.py`](../../../scripts/event_classifier_pilot.py), using only causal training
representations: natural objective versus capped recording/group-balanced
objective with the same head initialization, update count and exposure. This
separates a classifier problem from a representation problem. Do not train or
select the new head on the validation predictions used to assess it.

Pilot recipe: load the verified epoch-25 per-ID-gap checkpoint, freeze its entire
state and disable dropout, then initialize two copies of its 129-parameter linear
classifier. Train for **five head epochs**, AdamW LR 0.001 and weight decay 0.01,
using the original chronological loader and optimizer windows. Both heads consume
the same detached representation from each forward pass. Only positive frames
receive recording weights; negatives retain weight one and unknowns are masked.
Training-only positive counts determine capped equal-mass weights (maximum 10),
with the total positive weight preserved. This balances recordings, not reviewed
attack families, and does not use the historical global positive weight 46.66.

Evaluate the original and both final adapted heads on the full existing validation
cohort, using one common frozen forward pass and identical payload support/scores.
Report aggregate and recording AP, recording macro AP and diagnostic confusion
metrics at 0.5. Select no epoch or threshold on this cohort. Save full predictions,
training coverage/weights, source/config/dependency provenance and head-only
artifacts bound to the base checkpoint SHA. These artifacts represent a separate
adaptation stage, not a resumable full-model checkpoint. The production preset
and model implementation remain unchanged.

```bash
# Inside one single-A100 Slurm allocation; OUTPUT must not exist.
python -m scripts.event_classifier_pilot --config WINNER.yml \
  --checkpoint WINNER.ckpt --output OUTPUT
```

Eight synthetic CPU tests cover capped positive mass, training-only weights,
unknown-label masking, window normalization, paired cap-one identity, causal
readout parity, frozen parameters/buffers, exact row/tail coverage and hook cleanup.
The full CPU suite passed **133 tests** (24 compute/CUDA cases deselected).
Ruff, documentation lint and the strict documentation build passed.

#### November 1 pilot result: retain the original candidate

One A100 job, **8251729**, completed successfully in **2m34s**, including the eight
focused tests. Each head received 660 updates across five complete exposures of
8,526,701 training frames. Evaluation covered all 12,758,965 validation frames.

| Final head | Aggregate AP | Recording macro AP | Recall at 0.5 | False-positive frames at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Original epoch-25 classifier | 0.925671 | 0.504552 | 0.893186 | 3,699 |
| Ordinary BCE adaptation | 0.933404 | 0.489161 | 0.969493 | 3,744 |
| Capped recording-positive adaptation | 0.927782 | 0.505310 | 0.961956 | 3,741 |

The balanced head barely changes macro AP relative to the original (+0.000757).
It does not fix the weakest Silverado captures: double AP falls from 0.006380 to
0.003352 and force-neutral from 0.035643 to 0.018150; both still have zero recall
at 0.5. Fuzzing AP changes from 0.002617 to 0.002665, with unchanged 1.16% recall.
The all-normal Silverado capture has five false-positive frames versus three
originally; Impala remains zero. Ordinary adaptation improves aggregate ranking
but reduces recording macro AP. **Neither adapted head replaces the original.**
Do not launch an end-to-end weighted fit on the strength of this result. This
single fixed-budget/cap pilot does not establish that all head adaptation or
balancing fails, or prove a representation defect.

The artifact audit exactly reproduced **all original aggregate and per-recording
metrics**, verified identical payload metrics and validation coverage across
heads, preserved positive mass at 178,904 with final weights capped at ten,
confirmed unchanged frozen parameters/buffers and base checkpoint bytes, and
reloaded both head artifacts successfully. This also extends the cleanup's
checkpoint evidence to full-cohort metric reproduction, not full-frame bitwise
prediction equality or another end-to-end training run.

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-classifier-pilot-20261101T194504Z/`.
`pilot/pilot.json` contains the complete results, counts, weights and provenance;
`pilot/scores/{original,ordinary,balanced}/` holds full predictions;
`pilot/classifier-heads.pt`, `artifact-audit.json`, `submission.json` and
`pilot-8251729.log` retain the artifacts and verification evidence. Runtime source,
manifest, config and checkpoint hashes passed before execution. No target files
were opened and no threshold was fitted.

If a future balanced-head pilot improves weak groups convincingly, test that
single change in end-to-end training.
Implement weights in `EventTrainingWindow` metadata and `_loss_sums` /
`training_step`, not by dropping events or breaking chronological streams.
Freeze capped group weights from training data and normalize their mean over
known training rows to one. For an optimizer window, use
`sum(weight_i * BCE_i) / known_target_count`, with the denominator covering the
whole window and its actual tail. Do **not** divide by the sum of weights inside
each window: with one stream and mostly single-recording windows, that would
cancel a constant recording weight and defeat the intervention. Keep a separate
eligible normal-byte denominator for the payload loss. Verify the objective
against an independent serial calculation, including single-group windows.

Recording identity is already explicit. Attack-family labels need a reviewed
training metadata contract; `Recording` currently has no family field. Do not
infer families from filenames inside model execution. Version manifest/cache
identity deliberately if metadata changes. Count independent captures as well as
frames, cap rare-group weights, and keep normal exposure represented. Group DRO
and focal/effective-count loss are follow-ups only if simple balance warrants them.

A shuffled recording schedule is another separate hypothesis. If tested, permute
recording assignment deterministically from `(seed, epoch)`, preserving every
recording's chronology, independent state and exact tail coverage. Persistent
workers must receive the actual epoch schedule; update checkpoint data identity
and verify resumed versus uninterrupted optimizer/RNG equivalence.

### P3. Learn local per-ID payload history alongside the retained global model

This is the next architecture experiment if diagnostics show missing temporal
payload/context information. The current graph stores preceding **global-encoder
states** at each ID; it is not a recurrent encoder over that ID's own sequence.
The gap result motivates testing local history but does not prove recurrence will
help or that the gain is more than a timing shortcut.

Extend `EventGraphMambaState` with a per-recording bank updated by one shared small
GRU or state-space cell. Retain raw observations and the selected timing input.
Use shared parameters across IDs, zero initialization and a declared unseen-ID
behavior; avoid a fixed learned vocabulary that assumes cross-vehicle ID semantics.

For each event:

1. Read preceding local and global states.
2. Forecast the current payload from those states and the current header.
3. Encode the current raw observation and update only its ID's local state.
4. Update global context and classify using current local/global representations
   and the existing causal graph aggregate.
5. Commit state for subsequent events.

Repeated same-ID occurrences inside a chunk must update sequentially. Forecasts
must not see the byte they predict. Keep recording resets, FP64 time checks,
chunk-boundary detachment, explicit memory limits and no silent history eviction.
Use a new checkpoint/state identity and explicit weight initialization; never
relax strict resume checks to accept a changed architecture.

Begin with an independent serial output/state/gradient oracle. Compare this one
mechanism against the retained candidate at matched exposure, seeds and optimizer
budget. Add a parameter-matched candidate control if capacity grows materially.
Measure preprocessing, state memory and latency before optimizing segmented scans.
Do not reintroduce the retired graph-age bias as part of this change.

### P4. Improve payload learning only where diagnostics justify it

The historical selected payload head has aggregate AP 0.7344 / AUC 0.9953, while
the November 4 100-epoch fit has payload AP only 0.015938 at its classifier-selected
epoch 81. Keep the execution and epoch identities explicit. Inspect byte/ID/vehicle
normal-score distributions, counters, high-entropy bytes and weak-family overlap;
normal-byte prediction loss and attack-ranking quality are different measurements.
The classification-only baseline control did not isolate payload utility on the
selected per-ID model.

The November 4 frozen-checkpoint audit above measures shared-gradient norms,
cosines and clipping, including conflict in 6/12 final-checkpoint joint-loss
observations and an 84-update classifier-only tail. Log these quantities during
actual optimization before attributing the learning-curve swings to conflict.
Test one loss-schedule or gradient-balancing intervention at a time; PCGrad
remains conditional. If normal coverage limits representation learning,
compare normal-only causal pretraining followed by supervised fine-tuning with
an equal-exposure joint-training control. Only two training captures are currently
verified normal, so collecting more independently reviewed normal driving modes
may matter more than adding layers.

Pretraining may use only explicitly approved training roles. Save its stage,
objective and manifest identity; fine-tuning loads compatible encoder weights into
a fresh optimizer. It is not ordinary resume with a changed training population.
Additional normal reference captures need a reviewed protocol/manifest revision.
A later autoregressive byte head may model same-payload dependencies, but must
mask the target and later bytes. Offline masked reconstruction and causal
forecasting are different tasks and must be evaluated as such.

For optimization stability, inspect full loss/gradient curves before extending
training. A conservative learning-rate decay pilot is separate from family balance
or architecture changes and needs equal-step controls. The epoch-24 AP dip does
not by itself identify learning rate, overfitting or a numerical defect as its cause.

### P5. Calibrate operating points and test complementary heads independently

Reserve source calibration and independent assessment captures, grouped by
recording/session and content identity. The current role enum has source
`train_*` / `val_*` and target roles, but no explicit source calibration/final-test
roles. Add a reviewed evaluation-role contract and evaluator without expanding the
fit loader's training population. `target_calibration` is not a substitute for a
source development split. Do not repurpose already-used validation as untouched test.

Temperature scaling can improve probability calibration, but a positive global
rescaling is monotone: it preserves ranking/AP and the 0.5 decision boundary.
It cannot repair poor weak-family ranking. Choose thresholds on calibration data
under the declared operating requirement, then freeze them for assessment.

Compare classifier and payload scores alone before any fixed or learned fusion.
Fit a combiner only on separate development or recording-grouped out-of-fold
predictions, with source-only normal-score fallback for unsupported IDs. A union
changes the false-alert rate; an AND rule may veto payload-only attacks. Either
requires fresh calibration using the actual fused scores and alert logic.

Declare alert windows, persistence/merging and refractory intervals. Report
false-positive frames, merged false alerts/hour and the measured normal hours.
No alert budget has yet been chosen; example rates are not existing acceptance
criteria. Quantile normalization does not guarantee future error rates under shift.
Trusted incident intervals are required for incident recall and detection delay;
frame-origin labels do not automatically supply them. No point adjustment that
credits an entire attack interval after one detected frame.

## 5. Acceptance and the next small experiment batch

Before another full fit:

- [x] Complete cleanup CUDA verification, including historical checkpoint parity.
- [x] Complete the saved-winner diagnostic report (November 3 source audit).
- [ ] Freeze selection/calibration/confirmation grouping and the metric rule.
- [ ] Reuse the verified winner as the reference; confirm seeds before promoting
  a new mechanism. Keep each mechanism a separate, reviewable experiment.

For every proposed change, preserve source/config/dependency hashes, manifest
identity, seed, prediction coverage and support flags. Test changed causality,
normal-only fitting, loss denominators, stream isolation, tails, fitted-buffer
loading and exact epoch-boundary resume. Report per-capture/per-family AP,
weak-group recall at a frozen operating point, aggregate metrics and runtime.
Only claim improved recall at a common false-alert budget after calibration and
independent assessment exist. Do not invent a universal improvement percentage.

The classifier core and optional EMA implementation are validated. Saved-score
novelty evaluation is complete; independent confirmation remains open. Saved
component evidence is reconciled and the five optional comparisons remain frozen
without full training submission. The December 2 readout refactor is also
verified. The completed weight screen retained weight 1; the graph-context
comparison is complete under that joint objective. See the current decision at
the top of this document. The completed frozen-head balance pilot has not earned an end-to-end weighted
fit. Calibration design and normal-data collection can proceed alongside
diagnosis. Keep larger models,
more epochs, bidirectional windows, synthetic attacks, target adaptation and
suppression timers deferred until their specific data/protocol requirements are
met. Do not recreate an eleven-arm standing suite to pursue these ideas.
