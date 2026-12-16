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

## Regenerate evidence

The exporter reads completed lab artifacts, verifies their identities and writes
a new output directory. It performs no training, candidate approval or target
scoring. Run inside a CPU Slurm allocation:

```bash
python -m scripts.event_publication_report \
  --evidence-root /path/to/experimentruns \
  --output /new/path/publication-evidence
```

Review the generated bundle before replacing the manuscript's copy. Compilation
does not regenerate evidence. Do not hand-edit numerical tables or historical
provenance to match a newer checkout.

## Document ownership

Current architecture lives in `docs/reference/`; current priorities live in
the root `NEXT_STEPS.md`. Dated empirical notes preserve completed findings and
receipts. [Archived plans](archive/README.md) preserve earlier proposals; they
are not current execution instructions. Other files in this directory are
working drafts and are excluded from the published documentation site.
