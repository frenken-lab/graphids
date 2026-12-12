# Paper drafts

Read the [model guide](../reference/graph-mamba-events.md) first for a short
architecture explanation and a three-frame example.

| File | Purpose |
| --- | --- |
| [model-methodology.typ](model-methodology.typ) | Classifier-core method, architecture figure, training and implementation appendices |
| [model-results.typ](model-results.typ) | Completed historical comparisons, evidence limits and prospective evaluation protocol |
| [publication-evidence/evidence.json](publication-evidence/evidence.json) | Full-precision tables and learning curves |
| [publication-evidence/evaluation-readiness.json](publication-evidence/evaluation-readiness.json) | Candidate roster audit; no recordings approved |
| [publication-evidence/evaluation-protocol.json](publication-evidence/evaluation-protocol.json) | Locked historical checkpoint/threshold anchors; approved roster empty |
| [evaluation-review/README.md](evaluation-review/README.md) | December 4 vehicle-identity proofs, additional normal-log leads and historical-use review; no holdout approved |
| [transfer-review/README.md](transfer-review/README.md) | December 12 model locks, historical input reconciliation and ROAD ingestion/label review; no target scored |

The classifier core now has a completed seed-42 shared-model source fit, recorded
in the [December 11 comparison](../empirical-notes/2026-12-11-shared-model-comparison.md).
The manuscripts' numerical evidence remains the frozen historical bundle.
The completed historical classifier-only objective retains
full execution with zero payload-loss weight. EMA quality remains unmeasured.
Both manuscripts identify these variants explicitly.

## Compile

From the repository root, with Typst installed:

```bash
typst compile docs/drafts/model-methodology.typ docs/drafts/model-methodology.pdf
typst compile docs/drafts/model-results.typ docs/drafts/model-results.pdf
```

The checked-in evidence is sufficient to compile the results. Generated manuscript
PDFs are ignored. The curated learning-curve artifacts and their hashes belong to
the evidence bundle.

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
