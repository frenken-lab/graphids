# Current work

Updated: 2026-12-16.

## Current implementation status

The [transfer-input audit and consolidation](docs/empirical-notes/2026-12-16-transfer-input-audit.md)
are implemented in the working tree. Provenance helpers now live in the library,
cache verification uses explicit full-field checks, and the shared audit command
binds inputs, feature checks and bounded replay. Comparison modules now live in
`graphids/comparison/`, including study setup/training; detector modules live in
`graphids/detection/`. Active callers and provenance paths use these owners.
The follow-up code audit shares checkpoint loading, scoring and saved-score
validation, removes repeated per-recording AP work, shares causal payload fields
and places roster schemas in the data module. Its regression/parity checks await
the same allocation access; no transfer cause is inferred from these changes.
The [command catalog](scripts/README.md) now uses the shared `gx` interface;
only three repository maintenance scripts remain. Historical experiment/report
launchers and their workflow-specific tests are archived. Retained tests target
scientific and workflow invariants; independent numerical oracles remain.
Report-only library helpers from the first cleanup are retired with their callers.
Unused detector research modules and their tests are now archived. YAML presets
are reduced from 13 to four; all retained resolved settings are identical, with
the classifier core using one base and one override. The storage estimator,
group-check helper and AP alias that had only test callers are removed; tests
exercise the live metric and grouping operations directly.
Runtime validation and the
full data audit are **not executed**: Slurm rejected `rf15`/`pas1266`, and no
`rf15` association was returned. Restore allocation access, then run the prepared
validation and audit jobs from the execution record. Static checks pass and all
121 historical evidence artifacts remain unchanged. The earlier 290-test result
below applies to the December 15 implementation, not these working-tree changes.

## Next-session handoff

Completed work is committed as **`a454ac4`**: source repeats, CTAT + HCRL
training, frozen CAN-MIRGU assessment, implementation/tests and the full
19-page [paper draft](docs/drafts/paper.typ). The manuscript includes the
abstract, introduction, related work, methods, source and external results,
discussion, conclusion and appendices. It remains a research draft; author
metadata, venue formatting and submission preparation are unfinished.

Resume in this order:

1. **Audit the poor frozen transfer before proposing another experiment.** Read
   the [assessment record](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md)
   and its per-family/per-recording reports, then trace source and target data
   through timestamp units, CAN identifiers, payload lengths, frame order,
   feature construction, timing transforms, label polarity and score direction.
   Record concrete checks and findings in an empirical note. Do not assume the
   negative result is an implementation bug or alter publisher labels to improve
   metrics. Any discovered correction must preserve the original assessment
   and disclose the reason and revised execution separately.
2. **Resolve the evidence needed for a stronger external claim.** Check retained
   publisher material for original acquisition/replay groups and independently
   collected normal calibration/evaluation traffic. All current CAN-MIRGU
   recordings remain one conservative uncertainty group; 37 files do not supply
   37 independent acquisitions. If the retained material cannot establish these
   facts, document the exact missing evidence for the owner. The owner's earlier
   datasets were HCRL and CAN-Train-and-Test; reconstructing another paper's
   implementation is not a prerequisite for this disclosure.
3. **Review the paper's claim and submission requirements.** Keep the negative
   transfer result and mixed source-repeat ranking prominent. Do not claim
   statistical superiority, identifiable make/model generalization or incident
   alarms per hour. Published related systems have not been reproduced as
   matched baselines. Identify the target venue and required additions before
   treating the manuscript as ready for submission.

Further model development or normal calibration needs a prospectively specified
selection/evaluation boundary and a new locked plan. CAN-MIRGU outcomes are now
observed: do not tune on them and later describe them as untouched confirmation.
ROAD remains unapproved and unscored. Historical detector-composition experiments
below remain optional and separate from this paper's three-model assessment.

December 15 validation already completed: **290 CPU tests passed**, exact source checkpoint
guard equivalence on 65,536 frames, complete three-method target coverage and
paired identity/AP audit, strict documentation checks and all three manuscript
builds. All **121 local evidence artifact hashes** were rechecked at commit time.
No Slurm jobs remain active, and no full-study rerun is needed to resume the
audit. Compute and data-heavy work must continue inside Slurm allocations.
Frozen scores, raw data, checkpoints, job receipts and generated PDFs remain
outside Git. Start from the frozen assessment archive, which links its inputs:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/mirgu-frozen-assessment-20261215T205750Z/
```

## Completed paper and assessment state

The [publication completion](docs/empirical-notes/2026-12-15-publication-completion.md)
assembles a full [paper draft](docs/drafts/paper.typ), incorporates completed
source studies and resolves the repeat replay failure without changing its
exact-score acceptance rule. All 12 CTAT method/seed fits and all four CTAT + HCRL
source fits have complete metric audits and exact checkpoint replays. The tree
and neural workers reconstruct timing on their original CPU/GPU platforms;
a one-cell float64 platform difference caused the original whole-study attempt
to fail. That failed receipt remains preserved.
Mean non-DoS AP is 0.650178 for GraphIDS, 0.617685 without graph context and
0.671475 for GRU. GraphIDS has fewer mean false positives than GRU, but its
initial single-seed ranking advantage does not persist across the repeat cohort.
The [frozen CAN-MIRGU external assessment](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md)
is now complete on 37 recordings and 121,028,289 frames using the three original
locked source checkpoints. Non-DoS AP is **0.001419 GraphIDS**, **0.002381 GRU**
and **0.032108 histogram**. GraphIDS flags **75.0383%** of benign frames at its
source threshold; GRU flags 11.9935% and histogram 73.8839%. GraphIDS has poor
frozen transfer in this condition, and its source false-positive advantage over
GRU does not persist. These negative results belong in the paper.
The owner disclosed earlier HCRL/CTAT use and no earlier CAN-MIRGU use. Exact
target sessions remain unresolved, so all targets share one conservative union
group: the paired audit verifies physical-row/label identities and exact AP,
but reports insufficient acquisition support without a confidence interval.
Independent normal calibration and identifiable make/model extrapolation remain
unmeasured. A disclosed pre-score amendment raises only graph execution guards
to retain all 646 identifiers; real source logits stay exactly equal on 65,536
frames. Original models, timing profiles and thresholds remain unchanged.
All earlier evidence, including the unapproved proposal, stays preserved. ROAD
remains outside source training and unapproved. The main remaining empirical
need is documented independent acquisitions and prospectively separate normal
calibration/evaluation; this now-observed target cannot silently become an
untouched confirmation set for future model development.
The HCRL overlap audit found a shared 891,068-frame tail in all four attack
files. The pooled study keeps HCRL in training only and selects on CTAT; it
provides no independent or HCRL selection-performance evidence.
The current classifier core now has a completed shared-model source fit; older
training results use the historical variants listed in the
[model guide](docs/reference/graph-mamba-events.md#variants-and-evidence).
The user has authorized the [shared-model comparison](docs/reference/shared-vehicle-comparison.md).
Its histogram/GRU/GraphIDS source fits completed after comparison gates. The earlier
prepared component matrix remains optional and unsubmitted.

## Original shared-model comparison and review history

Compare one pooled histogram model, one causal GRU and one GraphIDS core on
identical reviewed frame inputs. The initial cohort is CTAT Impala/Silverado.
The [December 11 run record](docs/empirical-notes/2026-12-11-shared-model-comparison.md)
contains all three completed results. GraphIDS has the highest non-DoS AP
(0.742905) and fewest all-negative FP (2,804); GRU has higher non-DoS recall
(84.24% versus 79.01%) with 8,051 FP. Each uses the same source-normal FP budget.
Double spoofing and fuzzing remain poor for both neural models. These are the
original single-seed results; the completed repeats and external assessment above
supersede any candidate choice based only on that ranking.
Keep source-development results separate from held-out-vehicle/corpus assessment.
The assessment path supports frozen and independent-normal-calibrated thresholds;
its initial roster was empty. That initial preparation approved no new corpus
or independent data; the later bounded CAN-MIRGU admission is documented above.
The [December 12 transfer review](docs/empirical-notes/2026-12-12-transfer-assessment-review.md)
locks all three checkpoints and endpoints, reconciles retained input metadata and
checks 25,845,582 ROAD frames. At that review, no target was scored or approved; exact sender labels,
original acquisition groups and prior-use disclosure remain missing.
The comparison and review code now use the domain modules listed in the
[module map](docs/responsibilities.md); the CLI commands and frozen studies retain
their existing contracts.
The [refactor receipt](docs/empirical-notes/2026-12-12-comparison-modularization.md)
records exact synthetic numerical parity, the full CPU suite and the CUDA oracle.
The [storage cleanup](docs/empirical-notes/2026-12-11-storage-cleanup.md) freed
431.39 GiB while retaining historical metadata, raw inputs and active evidence.

## Historical detector-composition follow-ups

These optional source-development follow-ups remain separate from the current
paper's locked learned-model comparison. Independent evaluation takes priority.

1. Review the completed [original-selection + missing-ID experiment](docs/empirical-notes/2026-12-06-additive-timing.md).
   It retains all 44,151 original alerts and adds 177 non-DoS TP for four FP:
   4,234/4,606 non-DoS TP, 8,231 all-negative FP, 303 normal FP and 31,867 DoS TP.
   Every family's original TP count is preserved. Set an explicit all-negative
   FP cap, its reference baseline and family/recording/DoS retention requirements
   before selecting another operating point. A strict zero-FP-increase rule
   relative to the original selection excludes this composition.
2. Review the completed [schema-3 additive research bundle](docs/empirical-notes/2026-12-06-additive-bundle.md).
   Export reproduces all 12,758,965 source statistical rows, retains original
   alerts and verifies 1,408 classifier-prefix frames. Approved-normal calibration
   fits the original allocated base and a separately thresholded zero-allowance
   missing-ID branch, under one total normal budget. Branch exposure, frozen
   profiles and calibrated evidence/decision publication are enforced. Schema 2
   retains its distinct conservative zero-allocation semantics. The new bundle
   is available for review; freeze its identity and assessment protocol only
   after choosing acceptance constraints and approving independent acquisitions.
3. Review the completed [adjacent-byte context experiment](docs/empirical-notes/2026-12-06-payload-context.md).
   Neither it nor its temporal-byte control adds any alert at the fixed global
   zero-standalone-normal-FP threshold. Both preserve all 44,332 additive-detector
   alerts. A single-byte verified-normal `0x1A3` frame sets the threshold at
   22.4599; the largest remaining-miss context score is 16.9575. Keep this negative
   finding and the normal frame's label. Before another source run, specify one
   normal-only score-calibration hypothesis across IDs/payload lengths, including
   minimum exposure and total normal-FP accounting. Do not tune cutoffs from the
   observed misses or add another model without addressing the global normal tail.
   RPM remains 213/374, Silverado force-neutral 13/56, triple 781/941 and double
   354/356 under the additive detector. The earlier conservative parallel candidate
   has 181, 11, 805 and 354 respectively, with fewer all-negative FP (7,045).
4. Continue acquisition/provenance review below, then freeze the candidate and
   assessment protocol before independent confirmation. A new neural fit cannot
   resolve the missing independent population. Additional fits beyond the newly
   authorized shared-model comparison remain deferred.

The [earlier retention audit](docs/empirical-notes/2026-12-05-detector-retention.md)
found no family-retaining alternative among its 36 source candidates. The new
additive experiment now preserves original frame alerts, at the cost of four FP.
The [conservative parallel bundle](docs/empirical-notes/2026-12-05-parallel-bundle.md)
remains a separate research candidate. Both executable bundles have streaming
assessment scorers and bounded real-checkpoint verification. Neither is promoted;
both require approved independent data and an explicit acceptance decision.

The diagnostic implementation groups changed detections and remaining misses by
recording, CAN ID, signed timing deviation, profile support and distance to labeled
attack frames. This retrospective proximity is diagnostic, not an incident label
or model input. The follow-up support audit found 713 physical normal-training
pairs for `0x140`, but only 24 retained by the historical global stride. A bounded
per-ID extension adds 19 sampling-limited IDs while preserving existing statistics.
Separate gap thresholds retain the conservative rule's detections. The full CPU
suite passes (241 tests), with a separate prior passing CUDA additive assessment fixture.
The additive source replay and candidate export verify all 12,758,965
statistical rows and original alerts, reusing historical classifier evidence.
Classifier verification remains bounded to the documented prefixes. The original
selected system and all 19 publication/provenance
artifact hashes are preserved.

## Independent-evaluation deliverables

1. Complete original acquisition/replay and prior-use disclosure. The December 12
   review proves four extra Impala normal logs are published attack backgrounds;
   18 other pre-image hash checks remain rate-limited. No unobserved link proves
   independence. The December 4 vehicle corrections remain preserved.
2. Resolve actual file-level historical scoring where possible. The completed
   metadata reconciliation found 70 exact-hash CTAT input declarations and
   directory preparation covering all 232 files, plus 131 evaluation runs
   (99 CTAT, 32 HCRL Survival Analysis). Prepared inputs do not prove every file
   was scored; absent records do not certify untouched data.
3. Resolve ROAD sender-label and original-session evidence against the concrete
   28-capture proposal. Full frame-format/clock QC passes, but interval/ID/payload
   annotations are not verified per-frame sender identities. Keep the proposed
   six calibration acquisitions separate from the six normal and 16 injection
   evaluation captures; reconcile real session groups before approval. ROAD stays
   outside source training. If exact labels cannot be established, select a
   compatible corpus or predeclare a distinct proxy task before scoring.
   Freeze any approved groups under the locked shared-model assessment protocol
   in `configs/experiments/shared_transfer_assessment_v1.json`. The historical
   [detector protocol](docs/drafts/publication-evidence/evaluation-protocol.json)
   retains its separate checkpoint/threshold anchors.
   CAN-MIRGU now has a completed bounded frozen external-dataset assessment;
   it does not certify multiple independent sessions or normal calibration.
   Its public author folder has labeled injection logs and six
   benign day folders. All 38 selected original files now pass strict ingestion.
   The UCI container remains invalid; the original author text stays unchanged.
   Its lexical audit retains duplicate interval occurrences and records all
   trailing-comma edits in a derivative reader view. `Day_1` spans two recorded
   calendar dates. The owner has disclosed no earlier CAN-MIRGU project use.
   Exact sessions remain unresolved and all targets share one conservative
   group; use the [frozen assessment review](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md).
4. For a later historical detector-composition assessment, obtain its own valid
   roster and use the [dedicated detector assessment path](docs/reference/independent-detection.md)
   without target tuning. The completed CAN-MIRGU assessment covers the three
   locked individual classifiers. It enforces exact
   row coverage and separates calibration from evaluation. The historical
   `test_dataloader` still reuses source validation and is not this assessment path.

## Source tradeoff motivating the new work

At the same 0.01% verified-normal frame FP cap, classifier plus novelty detects
3,922/4,606 non-DoS positives with 6,955 all-negative FP. Adding the gap rule with
zero normal-FP allowance detects 4,046 (87.8419%) with 7,041 FP; the selected 25%
gap allocation detects 4,057 (88.0808%) with 8,227 FP. All three detect 31,867/31,878
DoS positives. Thus the selected allocation gains 11 additional non-DoS TP for
1,186 additional FP over the conservative gap candidate. Zero allocation still
allows gap scores above its conservative normal threshold to trigger.

The 10% gap allocation has 4,067 non-DoS TP and 6,718 FP, but loses one DoS TP
relative to the original floor and is therefore ineligible under that protocol.
Do not silently relax the floor or overwrite the original winner to favor it.
These are reused source-selection observations, not independent improvements.

## Historical detector-composition evaluation blocker

The [December 4 review](docs/drafts/evaluation-review/README.md) approves **zero
historical detector-composition evaluation recordings**. The later CAN-MIRGU
review separately admits the three fixed individual classifiers. Correcting the 12 identities yields 75 provisional files
requiring provenance/inspection review and 103 ingestion review; 54 remain
prior-use/inspection exclusions. The original December 2 evidence is preserved.
All 16 curated normal recordings have prior use or inspection. The 16 additional
upstream normal logs are leads, with replay lineage and historical use unresolved.
Missing reuse links do not establish independence. Additional component fits
cannot resolve this population gap.

## Implemented detector composition

The [independent detector pipeline](docs/reference/independent-detection.md)
compares the fixed classifier with novelty and optional timing, byte or saved
neural specialists at one total normal-frame FP budget. Development selection
prioritizes non-DoS recall with a DoS floor. A specialist must improve on
classifier plus novelty to become eligible for independent confirmation.
The empty assessment-roster template approves no traffic. No new training
is submitted automatically, and the historical evaluation protocol is unchanged.

The first completed [source composition study](docs/empirical-notes/2026-12-05-independent-detector-system.md)
selects classifier plus novelty plus gap. Non-DoS recall improves on reused
selection data, but all-negative FP increase; this candidate still requires
independent confirmation.

## Evidence to preserve

- [Publication results](docs/drafts/model-results.typ) and the hash-verified
  [evidence export](docs/drafts/publication-evidence/evidence.json).
- [Completed objective and graph controls](docs/empirical-notes/2026-11-23-ctat-publication-controls.md).
- [Novelty and EMA](docs/reference/event-novelty-and-ema.md): novelty is a
  saved-score diagnostic; EMA has no measured training-quality benefit.
- [Model evidence and deferred comparisons](MODEL_IMPROVEMENT_PLAN.md).

At the 0.01% verified-normal selection budget, joint/classifier-only OR decisions
have 4,515/6,955 FP across all 12,722,481 validation negatives. Novelty adds zero
FP on that reused cohort; this does not make the combined detector zero-FP or
validate a 0.01% all-negative FPR.

Historical job receipts, completed investigations and earlier instructions are
preserved in the [handoff archive](docs/empirical-notes/2026-12-02-handoff-history.md).
They describe past sessions and do not authorize new runs.
