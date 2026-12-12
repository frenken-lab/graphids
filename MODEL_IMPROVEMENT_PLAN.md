# Model evidence and deferred comparisons

The active implementation baseline is the classifier core: raw CAN frames and
pooled per-ID timing → shared Mamba → causal ID-memory attention → classifier,
trained with ordinary BCE. The [model guide](docs/reference/graph-mamba-events.md)
defines the architecture; [NEXT_STEPS.md](NEXT_STEPS.md) owns current priorities.

## Completed evidence

| Question | Finding | Record |
| --- | --- | --- |
| Objective sharing and late stability | Historical classifier-only supervision motivates the simpler core; a separate current-core source fit is now complete | [Training controls](docs/empirical-notes/2026-11-06-training-stability-and-task-sharing.md) |
| Shared current core versus temporal/tree baselines | GraphIDS has highest non-DoS AP and fewest all-negative FP; GRU has higher recall; one seed and reused source selection | [Shared comparison](docs/empirical-notes/2026-12-11-shared-model-comparison.md) |
| Graph context under the joint objective | Selected non-DoS/family/recording AP improves across three seed pairs; late stability favors no graph | [Publication controls](docs/empirical-notes/2026-11-23-ctat-publication-controls.md) |
| Vehicle-local timing | Retain pooled timing as the default | [Normalization ablation](docs/empirical-notes/2026-11-02-vehicle-normalizer-ablation.md) |
| Fixed ID novelty | Complements fuzzing detections on reused source validation; known-vehicle profiles required | [Novelty evidence](docs/reference/event-novelty-and-ema.md) |
| Independent assessment | No approved roster; normal acquisitions have prior use or inspection | [Readiness audit](docs/drafts/publication-evidence/evaluation-readiness.json) |

Exact tables and curves are generated from the [publication evidence](docs/drafts/README.md).
Implementation parity, selected validation performance and independent evaluation
answer different questions; none substitutes for the others.

## Detector-system implementation

The [independent detector pipeline](docs/reference/independent-detection.md)
separates trained classifier scores, frozen novelty/timing/byte controls and
optional historical payload comparators from a combined OR decision policy.
It provides source development selection at a total 0.01% normal-frame FP
budget and a separate approved calibration/evaluation path. A second learned
model is evidence-gated; this implementation adds no full fit.
The [completed source study](docs/empirical-notes/2026-12-05-independent-detector-system.md)
selects classifier plus novelty plus a statistical timing-gap specialist. It
improves non-DoS recall on reused selection while increasing all-negative FP.
Independent improvement remains unmeasured until a reviewed roster is approved.
The [December 12 transfer review](docs/empirical-notes/2026-12-12-transfer-assessment-review.md)
locks the three learned models and records the remaining CTAT/ROAD evidence gaps.

## Deferred comparisons

Independent evaluation is the first empirical priority. Choose later training
from a specific paper claim rather than completing every available configuration.

| Intended claim | Missing comparison |
| --- | --- |
| Mamba adds value | Matched pointwise and simpler temporal baselines with the same data, features, selection rule and reported compute |
| Graph context helps BCE-only training | Matched graph-on/off classifier-core runs; historical joint controls do not settle this |
| The stripped core retains training quality | Fresh matched implementations with explicit initialization/RNG provenance |
| EMA improves quality or stability | A separately justified fit measuring live and EMA weights |
| Novelty generalizes | Independent captures and approved known-vehicle normal profiles; separate unknown-vehicle abstention reporting |

Five classifier-core comparisons are already prepared and unsubmitted.
`scripts.event_core_study` records their frozen configurations and verification;
preparation is not a reason to submit them. Keep historical artifacts unchanged.

Local per-ID recurrent memory, focal loss, encoder splitting, gradient surgery,
fusion and further hyperparameter screens remain research proposals. Additional
normal coverage requires its own provenance and split review.

## Historical records

The full earlier plan, measured diagnostics and job receipts are retained in the
[archived model plan](docs/drafts/archive/MODEL_IMPROVEMENT_PLAN.md).
Earlier architecture proposals are indexed in the [plan archive](docs/drafts/archive/README.md).
Their schedules and instructions are historical.
