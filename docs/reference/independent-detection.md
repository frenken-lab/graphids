# Independent detector research pipeline

The pipeline combines an independently trained classifier with fixed ID novelty
and, when development evidence supports it, one normal-behavior specialist.
It evaluates frame decisions offline. Live ingestion, missing-message timers,
incident grouping and new neural training are outside this implementation.

The classifier and specialists retain separate parameters and scores. A frozen OR
policy produces binary frame decisions and component reason flags. Its output is
not a calibrated attack probability. Historical joint and single-task models
remain comparators with their original implementation and checkpoint identities.

## Implementation and compatibility

The implementation lives in the `graphids.detection` package. The public
`Evidence`, `Policy`, threshold, decision and report functions retain their
existing imports and signatures. Legacy `graphids.detection_*` modules forward
to this package; they contain no duplicate detector implementation.

| Package area | Responsibility |
| --- | --- |
| `core` | Evidence, policies, thresholds and OR decisions |
| `profiles` | Frozen ID/timing/byte profiles, adjacent-byte context, normalization and recording-local timing streams |
| `artifacts` | Profile/evidence/decision serialization, hashes and exact row coverage |
| `analysis` | Population reports, error attribution, tradeoffs and retention |
| `assessment` | Reviewed rosters and prospective calibration/evaluation |
| `source` | Metadata-only configuration/lineage checks, source loading, normal-only thresholds and common publication |
| `workflows` | Source studies, diagnostic reports and bundle export |

The existing `python -m scripts.event_detection_*` commands remain available as
thin argument-parsing wrappers. Source studies no longer import another
detection command for reusable helpers. Hypothesis workflows record their
protocol before the shared loader opens source caches. Experiment-specific
schema, profile-lineage and acceptance checks remain explicit. Schemas 1–3,
policy identifiers, component names, causal scoring, normal-FP accounting and
the existing statistical definitions remain unchanged.

The [dataset selection audit](dataset-selection.md) explains why registered data
may be present locally without belonging to a training manifest. Consolidating
detector code does not retrain the classifier or expand its training population.

## Components and selection

| Component | Training/profile source | Abstention |
| --- | --- | --- |
| Classifier | Original supervised source fit | Requires complete frame scores |
| ID novelty | Vehicle-local normal-training ID union | Unprofiled vehicle |
| Gap deviation | Existing vehicle-local robust normal-training statistics | Unknown vehicle, unsupported ID or first occurrence |
| Marginal/transition bytes | Frozen normal-training sparse byte counts | Unprofiled vehicle, unverified/missing payload or untrained byte position |
| Neural payload comparator | Original per-head selected historical fit | Original payload support |

All profiles use verified-normal `train_query` captures only. Labels are absent
from detector evidence and policy application. Observations advance causal
history without updating fitted statistics. History resets per recording and
continues across computational chunks. Transition smoothing and timing support
retain the existing controls' definitions.

The primary development objective is non-DoS frame recall at **0.01% empirical
verified-normal frame FPR**. The report also uses the existing 0%, 0.001% and 0.1%
budgets. Each budget permits `floor(rate * normal_frames)` false-positive frames.
Novelty consumes its allowance first. Continuous thresholds divide the remainder
between classifier and one specialist, with specialist shares
`0, 0.1, 0.25, 0.5, 0.75, 1`. A zero share sets a zero-FP threshold on
normal fitting data; it does not disable the component on attack observations.
Tied scores remain together. Unsupported observations
never trigger, but remain in exposure and recall denominators. Novelty can make a
combination infeasible; no fallback silently changes the selected components.

A specialist is eligible only when it strictly increases non-DoS TP over
classifier plus novelty and does not lose DoS TP relative to classifier alone.
Selection maximizes non-DoS TP, then minimizes all-negative FP and component count,
then uses lexical candidate ID. Classifier alone is always a candidate. This is
reused-source development selection, not independent confirmation.

## Source comparison

Run inside a CPU Slurm allocation with a new output directory:

```bash
python -m scripts.event_detection_report \
  --suite /path/to/completed-classifier-suite \
  --comparator joint_payload=/path/to/completed-joint-suite \
  --comparator independent_payload=/path/to/completed-payload-suite \
  --output /new/path/detector-study
```

Comparator arguments are optional. The report chooses each head's original
earliest maximum aggregate-AP epoch. It requires retained predictions and the
corresponding checkpoint, including payload checkpoints in their subdirectory.
Untrained heads and cohort mismatches are rejected. It reproduces classifier
metrics before studying combinations. No fit or target access occurs.

The output includes `system.json`, normal profiles, indexed evidence and decisions,
full population reports, source/dependency identities and artifact hashes.
Every sidecar binds recording identity, source digest, physical row offset and
row count. Historical six-column `EventScores` files remain unchanged. Reports
separate normal exposure from negative frames inside attack captures, retain
unknown-label coverage, and show gained/lost detections after thresholds change.
Reported timing excludes cached neural inference. Recording spans are summed
exposure, not proof of independent acquisitions or operational alerts/hour.

## Source tradeoffs and error attribution

Analyze an existing source report inside a CPU Slurm allocation, without new
training or threshold fitting:

```bash
python -m scripts.event_detection_diagnostics \
  --report /path/to/detector-study/report.json \
  --report-sha256 EXPECTED_REPORT_SHA256 \
  --output /new/path/detector-diagnostics --plot
```

The report reproduces the frozen baseline and selected decisions from the saved
evidence before attributing errors. It verifies source identities, hashes and
exact row coverage. The original selected system stays unchanged; this command
does not export a replacement system or access assessment traffic.

The Pareto frontier maximizes non-DoS TP and minimizes FP across **all validation
negatives** on the same population. Equal-coordinate policies remain visible.
Separate frontiers show the tradeoff with and without a zero DoS
TP-loss constraint, relative to classifier plus novelty. Normal-recording FP
remain separate from negative-frame errors in attack recordings. All candidates
must still satisfy their original verified-normal frame budget.

No new policy is recommended by default. An explicit `--max-fp-increase 0`
requests a post-hoc recommendation with no all-negative FP increase relative to
classifier plus novelty. A value of `0.02`, for example, permits a 2% increase;
the count cap is rounded down. `--max-dos-tp-loss` defaults to zero and requires
an explicit FP cap when changed. Specialists must still add non-DoS TP beyond
classifier plus novelty. These options describe development tradeoffs, not an
independently validated operating point. The attributed `--candidate` defaults
to the original winner even when a different policy is recommended.

`report.json` and `attribution.csv` group new/removed FP, gained/lost TP and
remaining misses by recording, CAN ID, signed gap direction, profile support and
proximity to labeled positive frames. Directions compare clipped log gaps with
the frozen normal-training median. `--near-attack-seconds` defaults to 0.1;
proximity may use future labels as retrospective metadata only. It does not
establish an incident interval, benign bus disruption or a changed ground-truth
label. Example rows are the earliest per category, not a representative sample.

`frontier.csv`, `report.md`, the analysis protocol and artifact hashes accompany
the JSON. `--frontier-only` skips raw source/cache loading and attribution.
`--plot` additionally writes scientific SVG/PDF figures and requires Matplotlib;
the default command has no plotting dependency.

### Family and recording retention

Compare the original selected policy with every feasible source candidate at
the primary budget, optionally joining a hash-bound refinement report:

```bash
python -m scripts.event_detection_retention \
  --report /path/to/detector-study/report.json \
  --report-sha256 EXPECTED_REPORT_SHA256 \
  --refinement /path/to/source-refinement/report.json \
  --refinement-sha256 EXPECTED_REFINEMENT_SHA256 \
  --output /new/path/detector-retention
```

This CPU analysis reads saved report summaries only. The refinement must name
the exact parent report and source system. Repeated reference policies must
have identical frozen policies and absolute counts. Family and recording keys,
positive/negative/unknown populations, group partitions and normal-frame budgets
must agree. Assessment systems are rejected.

The report lists TP losses by family and recording separately, plus frontiers
under each zero-loss requirement. A family total can hide a vehicle-specific
regression; equal TP counts can also conceal changed detected frames. A retaining
improvement must retain every group's TP count, have at least as many non-DoS TP
and no more all-negative FP, with one of those totals strictly better. These are
explicit sensitivity analyses, not adopted acceptance criteria or a recommendation.
No FP-increase cap, threshold, policy or exported system changes.

## Source gap refinement experiment

Run the fixed follow-up experiment inside a CPU Slurm allocation:

```bash
python -m scripts.event_detection_refinement \
  --report /path/to/detector-study/report.json \
  --report-sha256 EXPECTED_REPORT_SHA256 \
  --output /new/path/gap-refinement
```

The command records its protocol before opening source caches. It audits all
verified-normal training IDs, comparing physical predecessor pairs with the
historical global-stride sample. An ID with at least 32 physical pairs but fewer
than 32 sampled pairs is marked `sampling_limited`. The audit reproduces the
frozen profile's support decisions before extending it.

Four additional specialists test separate hypotheses: extended timing support,
early-gap byte corroboration, their combination, and parallel gap branches.
The extension retains the
old pooled and supported-ID statistics exactly. It fits only missing IDs, using
up to 65,536 evenly spaced same-ID pairs per normal-training recording, and still
requires at least 32 sampled pairs. Recording boundaries reset predecessors.
Historical model normalizers and `fit_controls` retain their original behavior.

The corroboration rule permits an early-gap trigger only when supported byte
transition evidence exceeds that vehicle's normal-training 99th-percentile
score. Its threshold is the next float above the percentile, keeping ties
together. Late-gap support is unchanged. These are fixed hypotheses, without a
percentile search or ID-specific attack-label tuning.

All new arms use the frozen classifier-plus-novelty threshold and a zero-FP
specialist allocation. Gap thresholds are fitted on verified-normal source
validation only, then attack labels provide reporting metrics. An arm with no
supported normal calibration exposure is reported infeasible. The command
checks that every feasible new arm preserves every baseline decision and fits
the total normal-frame budget. This preserves baseline detections, while
all-negative FP and complementary specialist TP still require measurement.

The parallel arm independently calibrates the original gap branch and a branch
supported only on newly added IDs. Each gets zero normal-validation FP allowance;
their OR is a binary specialist score. This prevents a high threshold on newly
profiled IDs from suppressing original gap detections. The command additionally
checks that every original zero-share gap decision survives in the parallel arm.
`--prior-refinement /path/to/report.json` records a preceding experiment when a
follow-up was motivated by its results. It verifies the same source-report
identity; the preceding artifacts remain unchanged. Such a follow-up is adaptive
source development, not a prospectively independent comparison.

The report includes the support audit, extended profiles, training byte
thresholds, per-family/recording metrics and changed detections. Added evidence
sidecars contain the four new components and the raw missing-ID gap branch;
their parent evidence remains linked
separately. Saved decisions, input/source identities and artifact hashes make
the source comparison reproducible. It neither selects a winner nor exports a
replacement system. Independent assessment requires a separate frozen protocol
and approved acquisitions.

## Preserve the original selection and add missing-ID timing

Run one fixed adaptive source experiment inside a CPU Slurm allocation:

```bash
python -m scripts.event_detection_additive \
  --refinement /path/to/source-parallel-followup/report.json \
  --refinement-sha256 EXPECTED_REFINEMENT_SHA256 \
  --output /new/path/original-plus-missing --chunk-events 8191
```

The experiment retains the original selected classifier threshold, novelty rule
and gap threshold, then ORs the already frozen missing-ID branch. It fits no
profiles or thresholds and searches no allocation grid. The source policy is
named `gap_additive`; its binary specialist represents the OR of the two frozen
gap triggers. Its allocation metadata is inherited from the original selection,
and its binary threshold of one is a decision encoding, not a new calibration.

Before opening source caches or evidence, the script publishes the composition
and input identities in `protocol.json`. It checks exact parent report, system,
evidence and source-manifest lineage. The existing streaming scorer replays gap,
novelty and missing-ID scores/support against frozen sidecars across all source
validation rows. The original and conservative parallel references must reproduce
their published counts. Each composed frame decision must equal the original
alert OR the missing-ID trigger, preserving original false positives as well as
true positives. The missing-ID branch must have supported verified-normal
exposure and add zero alerts there; normal FP must equal the original achieved
count and remain within its allowance.

The report includes per-family/recording TP/FP changes, original-alert retention,
full row coverage, source/dependency provenance, new binary evidence, decisions
and artifact hashes. Full-source classifier scores are reused; neither weights
nor target recordings are opened. The output is a source diagnostic, without
an executable `system.json`. The export path below supports this variant with a
separate schema-3 allocation and calibration contract. Schema 2 continues to
describe the conservative zero-allocation candidate. An all-negative FP acceptance cap remains a separate
decision; normal-recording zero added FP does not imply zero added FP in attack
captures.

## Export and verify a parallel candidate

The parallel source prototype has a versioned executable research bundle. Run
export in a Slurm allocation with the checkpoint's required device:

```bash
python -m scripts.event_detection_bundle \
  --refinement /path/to/gap-refinement/report.json \
  --refinement-sha256 EXPECTED_REFINEMENT_SHA256 \
  --output /new/path/parallel-candidate --device cuda
```

Detector schema 2 records `stage: source_candidate`, both gap thresholds, the
extended-profile artifact and explicit added-ID masks. Schema 1 systems retain
their original behavior. The extension must preserve every legacy statistic,
normal ID set and training-recording identity. Masks must exactly describe new
timing IDs. Invalid masks, changed tables, unsupported schema versions and nested
artifact hash mismatches are rejected.

Export performs no fitting. It reproduces every source statistical score,
support mask and candidate decision, retaining cached classifier evidence. It
also checks up to 128 frames per source validation recording against the frozen
classifier checkpoint, comparing chunked and standalone execution with saved
probabilities (`rtol=1e-5`, `atol=1e-6`) and unchanged fitted buffers. Use
`--prefix-frames` to change that bounded check and `--chunk-events` to change
statistical streaming chunks. This is a full statistical replay and bounded
neural verification, not a fresh full-cohort classifier scoring run.

Only after those checks pass does export publish `system.json`, source evidence,
decisions, verification metrics and artifact hashes. Export prepares a candidate
for review and approved assessment; it sets no acceptance constraints and does
not promote a winner or validate independent performance.

The assessment commands below accept the new bundle. A parallel statistical
stream carries only observed timestamps for profiled IDs, resets per recording,
and rejects changed identity, skipped/repeated rows or decreasing clocks. Unknown
vehicles abstain from both gap branches and novelty. Classifier scoring remains
active. No future frames or labels enter statistical scores.

Normal-only calibration independently re-estimates both zero-allowance gap
thresholds and the classifier/novelty thresholds. It keeps profiles and added-ID
masks fixed. Calibration refuses if either branch lacks supported normal
exposure; it cannot silently drop a branch. Saved calibration evidence and
decisions use the recalibrated branch thresholds. Evaluation restores exactly
that frozen system and roster, without adaptation.

### Additive research candidate (schema 3)

Provide both the original refinement and its hash-bound additive source report:

```bash
python -m scripts.event_detection_bundle \
  --refinement /path/to/source-parallel-followup/report.json \
  --refinement-sha256 EXPECTED_REFINEMENT_SHA256 \
  --additive-report /path/to/original-plus-missing/report.json \
  --additive-sha256 EXPECTED_ADDITIVE_SHA256 \
  --output /new/path/additive-candidate --device cuda
```

Schema 3 binds `base_policy`, the original allocated classifier/novelty/gap
detector, and `policy`, its composition with the missing-ID branch. The composed
policy must inherit the base classifier threshold, novelty flag, allocation,
normal exposure, total FP allowance and achieved FP exactly. Its specialist is
`gap_additive`, with binary threshold one. The base gap threshold must equal the
legacy threshold in `parallel_gap`, and both gap thresholds must be enabled.
Profiles and added-ID masks use the same strict extension checks as schema 2.
An additive policy or base allocation cannot be inserted into an older schema.

Export verifies exact source/refinement/evidence lineage and the frozen source
composition. It reproduces all additive statistical scores, supports, decisions
and per-recording counts, retains every original source frame alert, and requires
unchanged original verified-normal FP. Bounded checkpoint-prefix checks and
artifact publication follow the same sequence as the conservative exporter.
Neither export mode promotes a policy or adopts an FP acceptance cap.

Schema-3 calibration first fits the base thresholds on approved normal exposure
using the frozen source allocation. For `N` normal frames, the total allowance
is `floor(rate * N)`. Novelty consumes its count first; the gap receives
`floor(fraction * remaining)` and the classifier receives the remainder. A
separate missing-ID threshold lies strictly above every supported normal
missing-ID score, including frames already flagged by the base. This branch has
zero FP allowance and cannot spend the base budget a second time.

Calibration requires supported normal exposure for classifier and both gap
branches, finite active thresholds and a feasible base budget. Otherwise it
returns `not_ready` without exporting a calibrated system. The composed normal
decisions must exactly equal the calibrated base's decisions. Calibration binds
the updated base policy, both branch thresholds, parent system and reviewed
roster; saved evidence and decisions use those updated thresholds. Evaluation
restores them without adaptation. Original source-alert retention is a source
export check; recalibration on a new acquisition does not promise preservation
of the original source decisions or independent attack-family recall.

## Fixed adjacent-byte context experiment

Test one source-only payload hypothesis and its matched temporal-byte control
inside a CPU Slurm allocation:

```bash
python -m scripts.event_detection_context \
  --report /path/to/additive-candidate/report.json \
  --report-sha256 EXPECTED_CANDIDATE_REPORT_SHA256 \
  --output /new/path/payload-context
```

The parent must be a complete, uncalibrated schema-3 source candidate. The script
writes the hypothesis, input identities, smoothing mass and threshold procedure
before opening source caches. It fits added count tables only on verified-normal
`train_query` captures with verified payload lengths. Their recording identities
and row totals must match the archived base payload-profile metadata. Existing
temporal-byte tables and the complete detector remain frozen. Attack labels
enter reports, not the count fitting, score formula or threshold procedure.

For byte positions after the first, the context contains vehicle, CAN ID, byte
offset, the previous same-ID byte (or a missing-history sentinel), and the
preceding byte of the current payload. A frozen joint count predicts the current
byte with mass-32 backoff to the existing temporal probability:
`p = (joint_count + 32 * p_temporal) / (context_count + 32)`.
The first byte retains the temporal probability. Unseen contexts back off
exactly; observations never update fitted counts. Recording resets, missing
previous positions and the full 29-bit CAN-ID range are retained. Scores average
byte negative log probabilities, abstaining unless all current positions have
base training support. Scoring uses earlier frames and earlier byte positions;
it claims no live byte-stream ingestion or latency measurement.

Both the new context score and unchanged temporal-byte control get separately
fitted thresholds strictly above their maximum supported verified-normal source
validation score. Each arm is ORed with the frozen additive detector, with zero
added normal FP. Every existing alert must survive, including existing false
positives. This is one hypothesis with a matched control, not a threshold or
allocation grid. A lack of gain at this operating point is retained as evidence;
the command does not choose a new threshold or winner from attack labels.

Outputs include the frozen protocol, lossless count tables, raw and composed
evidence, decisions, context coverage, family/recording results, CAN-ID error
attribution, provenance and hashes. No neural inference, system export, target
access, acceptance-limit adoption or promotion occurs. This source diagnostic
does not change the schema-3 assessment contract or establish independent gain.

## Fixed normal-only payload-score calibration

The [December 7 experiment](../empirical-notes/2026-12-07-payload-calibration.md)
addresses the global raw-score normal tail before adding another payload model.
Run its single declared source comparison inside a CPU Slurm allocation:

```bash
python -m scripts.event_detection_calibration \
  --context-report /path/to/payload-context/report.json \
  --context-report-sha256 EXPECTED_CONTEXT_REPORT_SHA256 \
  --output /new/path/payload-calibration
```

The input is the complete, hash-bound context comparison and its uncalibrated
schema-3 source candidate. Both frozen byte models, classifier scores, additive
policy and recording identities remain fixed. The command records the hypothesis
and constants before source-cache access. Only verified-normal `train_query`
scores fit the mean and population standard deviation for each
`(vehicle, CAN ID, physical payload length)` group and byte arm. These are
resubstitution scores under the existing frozen normal-byte models. The fixed
transform is `(NLL - mean) / max(sd, 0.25)`; NLL and the scale floor use nats per
byte, and the normalized score is dimensionless.

A group needs at least 1,024 supported normal-training frames and 128 supported
verified-normal validation frames. Missing or insufficient groups abstain,
without pooling across IDs, lengths or vehicles. Calibration exposure qualifies
support but never changes location or scale. Payload provenance and current-byte
support remain required. Scoring does not use labels or update fitted tables;
the existing byte scorer resets history at recording boundaries.

Each normalized arm gets one global threshold strictly above its maximum
supported verified-normal validation score. Each standalone branch must produce
zero normal alerts, including on frames already flagged by the base. The base's
normal allowance applies once to the complete normal-frame population, including
unsupported frames. Composed normal decisions must exactly match the base and
retain all original alerts. Attack-capture negatives enter all-negative FP
reporting, never normal calibration exposure.

The bounded comparison reproduces both archived raw arms and reports their two
normalized versions with training statistics, support, thresholds, normal maxima,
added detections and family/recording retention. It performs no threshold grid,
neural fit/inference, target scoring, system export or promotion. This source
experiment does not change the approved-assessment calibration contract below.

## Approved assessment roster

Copy `configs/recording_reviews/detector_assessment_v1.json` to a new reviewed
roster. Its empty defaults deliberately return `not_ready`. Supply:

- `source_manifest_digest` from the system; a named `reviewer`; and
  `review_evidence` entries containing absolute metadata paths and SHA256 hashes.
- `source_groups`: every source-manifest recording key mapped to its reviewed
  original acquisition and replay-base group identifiers. Include all known
  derived/reuse links; missing links do not establish independence.
- `records`: objects with a standard `Recording` under `recording`, plus `family`,
  `modality` (`normal` or `injection` for this primary assessment),
  `role` (`calibration` or `evaluation`), `relationship` (`known_vehicle` or
  `held_out_vehicle`), and `acquisition_groups`.
- Explicit `approved`, `ingestion_reviewed` and `prior_use_disclosed` flags for
  every entry. `untouched` defaults false and is reported separately.

`recording` contains the existing required key, dataset, vehicle, session, absolute
CSV path, content SHA256, role and provenance fields. Calibration records use
`target_calibration`, must be verified normal, and must belong to source vehicles.
Evaluation records use `target_normal_test` or `target_attack_test`. Normal
exposure uses family `normal` with verified-normal provenance. Attack families
are reporting annotations; use `dos` for DoS. Suppression and masquerade are
rejected from this primary frame assessment and need a separate stress-case
protocol. Their zero frame labels do not establish normal exposure.

The assessment roster is separate from the source manifest so independent
known-vehicle acquisitions can be assessed without weakening the historical
held-out-vehicle manifest rules. Source content, source sessions, acquisition
groups and replay bases cannot overlap assessment. Calibration/evaluation groups
cannot overlap each other. File hashes and vehicle labels alone do not approve
an acquisition. The reviewer owns that decision; the software validates and
records it.

## Prepare, calibrate and evaluate

Preparation is metadata-only and does not require a Slurm allocation:

```bash
python -m scripts.event_detection_evaluate prepare \
  --system /path/to/detector-study/system.json \
  --system-sha256 EXPECTED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --phase evaluation --output /new/path/readiness
```

Run calibration/evaluation inside a suitable Slurm allocation. Official Mamba
checkpoints require CUDA; reference-backend fixtures support CPU verification.

```bash
python -m scripts.event_detection_evaluate calibrate \
  --system /path/to/detector-study/system.json \
  --system-sha256 EXPECTED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --cache-root /path/to/assessment-cache --device cuda \
  --output /new/path/calibrated

python -m scripts.event_detection_evaluate evaluate \
  --system /path/to/calibrated/system.json \
  --system-sha256 EXPECTED_CALIBRATED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --cache-root /path/to/assessment-cache --device cuda \
  --output /new/path/evaluated
```

Calibration only re-estimates thresholds for the previously selected allocation
and components, plus the frozen classifier/novelty comparators. It cannot select
new models or fit profiles. The new system binds its parent system and the entire
reviewed assessment roster; evaluation rejects a different roster. Alternatively,
evaluate the source-frozen system directly and report that threshold provenance.
Held-out-vehicle observations never calibrate thresholds or fit profiles.

The evaluator verifies approval before opening recordings or weights. It restores
checkpoint-owned normalizers and uses causal `stream` scoring directly, with
independent recording states and exact row coverage. It does not call the
validation-backed `test_dataloader`, fit a model, or adapt fitted buffers. The
existing historical evaluation protocol and evidence bundle remain unchanged.

The approved real evaluation roster remains empty. Passing implementation tests
does not establish detection improvement or independently calibrated error rates.
