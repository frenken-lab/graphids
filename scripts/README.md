# Command-line tools

Scientific workflows use the existing `gx` entry point (equivalently,
`.venv/bin/python -m graphids`) from the repository root:

| Command | Purpose |
| --- | --- |
| `gx comparison` | Frozen source study preparation, fitting, reporting and assessment |
| `gx comparison audit` | Hash-bound transfer-input checks and exact bounded replay |
| `gx can` | Recording integrity, provenance/input review and reviewed ingestion |
| `gx detector` | Prepare, calibrate or evaluate an existing frozen detector |
| `gx exp` | Typed experiment launch, Slurm submission, status and result ingestion |

Use `--help` to inspect a group or command. Numerical work and pytest run in
Slurm allocations. Read [NEXT_STEPS](../NEXT_STEPS.md) before data/model work.

Only three repository maintenance tools remain as scripts:

| Script | Purpose |
| --- | --- |
| `maintenance/lint_docs.py` | Documentation symbol and navigation checks; also used by pre-commit |
| `maintenance/scrape_clusters.py` | Refresh the cluster resource inventory |
| `maintenance/pack_event_scores.py` | Lossless packing of complete legacy score artifacts; implementation lives in `graphids.evaluation` |

`scripts/slurm/_preamble.sh` and `_epilog.sh` provide the shared job environment.
Historical source experiment, candidate-composition and report launchers were
retired with their workflow-specific tests. Their exact pre-retirement runtime,
including tests and configurations, is recorded in
[the archive inventory](../archives/source-workflows-2026-12-16.json).
Reproduce those workflows with their archived source and dependencies.

Add reusable operations to their `graphids` owner and current commands to
`graphids/cli`. Add a standalone script only for repository maintenance. The
[test invariant map](../tests/README.md) describes the retained coverage.
