# Paper drafts

Read the [model guide](../reference/graph-mamba-events.md) first for a short
architecture explanation and a three-frame example.

| File | Purpose |
| --- | --- |
| [paper.typ](paper.typ) | Full manuscript: abstract, introduction, related work, shared method/results, discussion, conclusion and appendices |
| [model-methodology.typ](model-methodology.typ) | Classifier-core method, architecture figure, training and implementation appendices |
| [model-results.typ](model-results.typ) | Completed historical comparisons, evidence limits and prospective evaluation protocol |
| [publication-evidence/evidence.json](publication-evidence/evidence.json) | Full-precision tables and learning curves |
| [publication-evidence/evaluation-readiness.json](publication-evidence/evaluation-readiness.json) | Candidate roster audit; no recordings approved |
| [publication-evidence/evaluation-protocol.json](publication-evidence/evaluation-protocol.json) | Locked historical checkpoint/threshold anchors; approved roster empty |
| [evaluation-review/README.md](evaluation-review/README.md) | December 4 vehicle-identity proofs, additional normal-log leads and historical-use review; no holdout approved |
| [transfer-review/README.md](transfer-review/README.md) | December 12 model locks, historical input reconciliation and ROAD ingestion/label review; no target scored |
| [shared-comparison-evidence/README.md](shared-comparison-evidence/README.md) | Byte-identical completed source reports for the manuscript's GraphIDS/GRU/tree table |
| [shared-training-review/README.md](shared-training-review/README.md) | HCRL sender/DLC ingestion, shared-frame overlap proof, reviewed training split and validation receipts |
| [source-repeat-evidence/README.md](source-repeat-evidence/README.md) | Historical nine-run snapshot; graph/tree metrics and exact checkpoint replays |
| [publication-completion-evidence/README.md](publication-completion-evidence/README.md) | Final four-method repeat metrics, complete 12-checkpoint replay, pooled study and unresolved independent candidates |
| [mirgu-review-evidence/README.md](mirgu-review-evidence/README.md) | Complete 38-file strict ingestion, publisher metadata audit, endpoint proposal and unapproved 37-record assessment roster |
| [mirgu-frozen-evidence/README.md](mirgu-frozen-evidence/README.md) | Complete frozen external-dataset results for all three original models, paired row/label audit, resource amendment and insufficient acquisition-support disposition |

The classifier core now has a completed seed-42 shared-model source fit, recorded
in the [December 11 comparison](../empirical-notes/2026-12-11-shared-model-comparison.md).
The results manuscript now reads the separate shared-comparison reports alongside
the unchanged historical evidence bundle. The complete three-seed four-method
comparison and its mixed effects are reported alongside the completed pooled
CTAT + HCRL source study. The older `source-repeat-evidence` bundle remains its
historical nine-run snapshot; the December 15 completion bundle adds the finished
GRU and full-study receipts. A separate frozen CAN-MIRGU external-dataset
assessment now reports poor GraphIDS transfer and all control/family results.
One conservative target group prevents acquisition confidence intervals or
independent normal calibration; no untouched-cohort claim is made.
The completed historical classifier-only objective retains
full execution with zero payload-loss weight. EMA quality remains unmeasured.
Both manuscripts identify these variants explicitly.

## Compile

From the repository root, with Typst installed:

```bash
typst compile docs/drafts/model-methodology.typ docs/drafts/model-methodology.pdf
typst compile docs/drafts/model-results.typ docs/drafts/model-results.pdf
typst compile docs/drafts/paper.typ docs/drafts/paper.pdf
```

The checked-in evidence is sufficient to compile the results. Generated manuscript
PDFs are ignored. The curated learning-curve artifacts and their hashes belong to
the evidence bundle.

The full paper imports the same method/results content functions as the standalone
drafts and uses one bibliography. It is a research draft, not a venue-formatted
submission. See the [December 15 completion note](../empirical-notes/2026-12-15-publication-completion.md)
for verification receipts and remaining independent-evaluation requirements.

The December 27 editorial revision distinguishes Lightning resume from
comparison-study inference checkpoints and updates the live/archived code map
and reproduction instructions. Numerical tables, reports and evidence manifests
remain unchanged. The bundles' `manuscript-sources.json` records still identify
their frozen December manuscript versions, rather than this later editorial copy.

## Regenerate evidence

The historical exporter is retired. To regenerate its evidence, restore the
[matching source-workflow archive](../../archives/source-workflows-2026-12-16.json)
and use its original command, dependencies and completed lab inputs inside a
CPU Slurm allocation. In that restored runtime, the consolidated exporter is
`python -m scripts.reports.publication`; it is not available in the live checkout.
Review the new bundle before replacing the manuscript's copy. Compilation
consumes checked-in evidence without regenerating it; numerical
tables and historical provenance must retain their original identities.

## Document ownership

Current architecture lives in `docs/reference/`; current priorities live in
the root `NEXT_STEPS.md`. Dated empirical notes preserve completed findings and
receipts. [Historical model progress](archive/README.md) retains dated model
investigations; superseded design proposals live with their frozen source in
the archive. Manuscripts and evidence bundles are excluded from the published
documentation site.
