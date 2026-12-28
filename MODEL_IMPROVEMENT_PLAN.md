# Model evidence and deferred comparisons

The active implementation baseline is the classifier core: raw CAN frames and
pooled per-ID timing → shared Mamba → causal ID-memory attention → classifier,
trained with ordinary BCE. The [model guide](docs/reference/graph-mamba-events.md)
defines the architecture; [NEXT_STEPS.md](NEXT_STEPS.md) owns current priorities.

## Completed evidence

| Question | Finding | Record |
| --- | --- | --- |
| Objective sharing and late stability | Historical classifier-only supervision motivates the simpler core; a separate current-core source fit is now complete | [Training controls](docs/empirical-notes/2026-11-06-training-stability-and-task-sharing.md) |
| Shared current core versus temporal/tree baselines | Three-seed mean non-DoS AP: GraphIDS 0.650178, GRU 0.671475; GraphIDS has fewer mean FP. Initial single-seed AP ordering does not persist | [Completed source studies](docs/empirical-notes/2026-12-15-publication-completion.md) |
| Graph context under BCE-only training | Matched three-seed graph-on/off controls complete; mean AP 0.650178 versus 0.617685 on reused CTAT selection | [Completed source studies](docs/empirical-notes/2026-12-15-publication-completion.md) |
| Graph context under the joint objective | Selected non-DoS/family/recording AP improves across three seed pairs; late stability favors no graph | [Publication controls](docs/empirical-notes/2026-11-23-ctat-publication-controls.md) |
| Vehicle-local timing | Retain pooled timing as the default | [Normalization ablation](docs/empirical-notes/2026-11-02-vehicle-normalizer-ablation.md) |
| Fixed ID novelty | Complements fuzzing detections on reused source validation; known-vehicle profiles required | [Novelty evidence](docs/reference/event-novelty-and-ema.md) |
| Frozen external assessment | CAN-MIRGU complete: GraphIDS non-DoS AP 0.001419 and 75.0383% benign-frame FPR; one unresolved acquisition group, no acquisition CI or normal calibration | [Frozen assessment](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md) |

Exact tables and curves are generated from the [publication evidence](docs/drafts/README.md).
Implementation parity, selected validation performance and independent evaluation
answer different questions; none substitutes for the others.

## Detector-system implementation

The [independent detector pipeline](docs/reference/independent-detection.md)
separates trained classifier scores, frozen novelty/timing/byte controls and
optional historical payload comparators from a combined OR decision policy.
It consumes frozen systems selected under a total 0.01% normal-frame FP budget
and provides a separate approved calibration/evaluation path. Source candidate
search and profile-building workflows are archived. A second learned model
remains evidence-gated.
The [completed source study](docs/empirical-notes/2026-12-05-independent-detector-system.md)
selects classifier plus novelty plus a statistical timing-gap specialist. It
improves non-DoS recall on reused selection while increasing all-negative FP.
Independent improvement remains unmeasured until a reviewed roster is approved.
The [December 12 transfer review](docs/empirical-notes/2026-12-12-transfer-assessment-review.md)
locks the three learned models and records the remaining CTAT/ROAD evidence gaps.

## Deferred comparisons

Auditing poor frozen transfer is the first empirical priority. Stronger external
claims require documented independent acquisitions and prospective calibration/
evaluation separation. Choose later training from a specific paper claim.

| Intended claim | Missing comparison |
| --- | --- |
| Mamba adds value | Matched pointwise and simpler temporal baselines with the same data, features, selection rule and reported compute |
| Graph context transfers beyond source selection | Completed BCE graph-on/off source controls do not establish an external benefit; any new assessment needs its own declared population and plan |
| The stripped core retains training quality | Fresh matched implementations with explicit initialization/RNG provenance |
| EMA improves quality or stability | A separately justified fit measuring live and EMA weights |
| Novelty generalizes | Independent captures and approved known-vehicle normal profiles; separate unknown-vehicle abstention reporting |

Five classifier-core comparisons are already prepared and unsubmitted.
The archived core-study workflow records their frozen configurations and verification;
preparation is not a reason to submit them. Keep historical artifacts unchanged.

Local per-ID recurrent memory, focal loss, encoder splitting, gradient surgery,
fusion and further hyperparameter screens remain research proposals. Additional
normal coverage requires its own provenance and split review.

## Historical records

The full earlier plan, measured diagnostics and job receipts are retained in the
[archived model plan](docs/drafts/archive/MODEL_IMPROVEMENT_PLAN.md).
Earlier architecture proposals are retained with their
[frozen source](archives/source-workflows-2026-12-16.json).
