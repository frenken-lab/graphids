# Evaluation provenance review — 4 December 2026

Read the [evidence note](../../empirical-notes/2026-12-04-evaluation-provenance-review.md)
for findings and limits. This bundle supplements the frozen December 2 publication
evidence. It approves no evaluation or calibration recordings.

| Artifact | Meaning |
| --- | --- |
| [review.json](review.json) | Verified upstream identities, normal-log leads, legacy evaluation activity and unresolved requirements |
| [remote-identities.json](remote-identities.json) | All 44 commit-pinned streaming/hash checks; no raw traffic |
| [identity-corrected-inventory.json](identity-corrected-inventory.json) | Recomputed group exclusions after exact vehicle proof; earlier statuses retained |
| [historical-inspection-summary.json](historical-inspection-summary.json) | Prior evaluation run identities and counts; no numeric model outcomes |
| [upstream-metadata/index.json](upstream-metadata/index.json) | Publisher/listing source URLs and hashes of saved metadata |
| [artifacts.json](artifacts.json) | SHA256 of each checked-in review artifact |
| [validation.json](validation.json) | Final focused tests, offline recount, docs and manuscript checks |

The 12 vehicle conflicts resolve to Traverse; acquisition lineage, ingestion and
inspection history remain separate checks. Sixteen upstream normal-log leads
are outside the curated inventory, but their independence and historical use are
unresolved. The original publication evidence remains unchanged.

## Reproduce the remote identity review

Inside a CPU Slurm allocation, with the recorded historical inspection report:

```bash
python -m scripts.event_evaluation_review \
  --plan configs/recording_reviews/ctat_evaluation_provenance_v1.json \
  --readiness docs/drafts/publication-evidence/evaluation-readiness.json \
  --history /path/to/historical-inspection.json \
  --output /new/path/provenance-review
```

The runner validates pinned URLs and the frozen inventory, then streams remote
files. Normal logs supply byte identities and clock metadata; conflicted labeled
files supply SHA256 only. It writes metadata, never raw traffic or predictions.
It recomputes group exclusions without erasing prior use and always leaves the
approved roster empty. Manual changes to a review JSON do not approve a holdout.

Historical inspection can be rechecked using `inspect_history.py` in the external
receipt directory linked by the evidence note. The compact summary here retains
the full report's identity and each evaluation run's ID.
