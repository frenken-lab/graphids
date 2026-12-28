# Snapshot implementation archive

`snapshot-2026-10-16.tar.gz` preserves the exact pre-consolidation working tree,
including tracked and untracked source, experiment configurations, tests,
`pyproject.toml`, and `uv.lock`. Its companion JSON lists every file SHA256,
the archive SHA256, original Git status and revision, and extraction smoke checks.
Secrets, generated sites, build outputs, Git internals, datasets and run artifacts
are excluded. Existing lake datasets, reviewed manifests, clock repairs,
checkpoints, calibration, and results remain in their original locations.

October 23 maintenance subsequently consolidated retained event predictions and
archived obsolete run directories and logs. Cleanup inventories, archive paths
and checksums are recorded under
`/users/PAS2022/rf15/graphids-cleanup-audits/20261023T182040Z/`.
Reviewed inputs, the active event cache, the October 16 event baseline and the
current comparison suite remain in place. The source archive above is unchanged.

To reproduce snapshot experiments, extract into a separate directory:

```bash
mkdir snapshot-reproduction
tar -xzf archives/snapshot-2026-10-16.tar.gz -C snapshot-reproduction
```

Use that directory's configuration, lockfile, tests and scripts. Snapshot weights
and calibration are incompatible with the active event model. The active runtime
supports only current primitives; restore historical configurations with their archived source.

The [December 11 cleanup](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-11-storage-cleanup.md)
removed retired `cache/v10.0.0` data tensors and completion markers, retaining
their metadata, hash sidecars, scalers and discovery artifacts. Reproduction now
requires rebuilding these derived tensors from raw inputs with archived source.
Active event caches, historical checkpoints and results remain in place.

## Source workflow retirement

The December 16 CLI/test consolidation retired older source experiment,
source-candidate and report launchers. The versioned inventory
`archives/source-workflows-2026-12-16.json` records the exact runtime archive path,
SHA256 and removed files. It retains the original source, configurations, tests,
lockfile and reference recipes, including workflows superseded by the current
shared-model comparison. Extract into a separate directory and use its matching
dependencies; current modules are not compatibility shims.

Scientific workflows now use `gx comparison`, `gx can`, `gx detector` and `gx exp`.
Only documentation lint, cluster inventory refresh and legacy score packing remain
as standalone maintenance scripts. Historical measured artifacts are unchanged.

## Research reduction

`archives/research-reduction-2026-12-16.json` records the verified external
pre-reduction runtime archive, its SHA256 and the retired files. It includes the
adjacent-byte research scorer, source-only detector diagnostics, their tests, all
13 original YAML presets and the three removed test-only helpers.

The live configuration retains four YAML presets with exactly identical expanded
and validated settings. The classifier core now extends the source base directly.
Historical scheduling, payload-objective and joint graph-control presets are
reproduced with their archived runtime. Model variants, training arithmetic,
frozen checkpoint identities and measured evidence are unchanged by this pass.

## Detector source-helper retirement

`archives/detector-source-workflows-2026-12-17.json` records the complete pre-edit
source archive and hashes for the retired detector candidate grid, packed-score
conversion and profile-building closure. Their original tests and fixtures remain
with the implementation. Use the earlier source-workflow archive for historical
command drivers, with its matching implementation; do not mix archived drivers
with current library modules.

Current detector assessment reads frozen profiles and calibrates a declared
policy. Its scoring, threshold, profile-loading and evidence-coverage definitions
are unchanged. Retained tests use explicit small frozen profile tables and keep
independent numerical oracles; runtime execution remains deferred for budget.

## Documentation cleanup

Superseded snapshot/temporal/fusion guides and design proposals have been removed
from the checkout. Their exact copies remain in the December 16 source-workflow
archive, alongside the implementation they describe. The
[documentation cleanup inventory](https://github.com/frenken-lab/graphids/blob/main/archives/documentation-cleanup-2026-12-22.json)
records removed paths, hashes and recovery locations. The obsolete concurrent
MLflow/NFS guide remains recoverable from Git history.

Dated empirical notes, manuscript evidence and model progress records remain in
the repository. Current architecture belongs in the live guides; historical
commands should be run only with their matching frozen source.
