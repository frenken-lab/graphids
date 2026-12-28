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

The December 16 source-workflow retirement is recorded in
[source-workflows-2026-12-16.json](source-workflows-2026-12-16.json). Its external
runtime archive contains the complete pre-retirement source, tests, configuration
and lockfile. Verify its recorded SHA256 before extracting to a separate directory.
Current commands use `gx`; retired workflow tests are reproduced with their
archived implementation. Historical measurement artifacts remain untouched.

[research-reduction-2026-12-16.json](research-reduction-2026-12-16.json) records the
following reduction of dormant detector research, historical presets and
test-only helpers. Its complete pre-reduction runtime includes the original
tests, 13 YAML presets and lockfile. The four live presets retain identical
expanded and validated settings; use the recorded archive for retired variants.

[detector-source-workflows-2026-12-17.json](detector-source-workflows-2026-12-17.json)
records the following retirement of source-only detector grid selection,
packed-score conversion and normal-profile fitting/publication. Its full pre-edit
archive retains the matching tests, fixtures, configuration and dependencies.
Current detector calibration/evaluation still loads frozen profiles and retains
independent scoring, budget, provenance and coverage checks.

[documentation-cleanup-2026-12-22.json](documentation-cleanup-2026-12-22.json)
records superseded guides and design proposals removed from the checkout. It
binds each removed file to its exact copy in the verified December 16 archive
or, for the obsolete MLflow/NFS guide, to its Git revision. Dated progress notes
and measured evidence remain in place.

[main-consolidation-2026-12-28.json](main-consolidation-2026-12-28.json)
records the merge of the current research work branch into `main`. Its complete
previous-main source archive preserves the earlier detector refactor, payload
normalization experiment, dataset audit, tests and dependencies. The merge keeps
the later module layout and workflow retirements; the four December 7 study
records remain unchanged in `docs/empirical-notes/`. The original dataset guide
is retained under `docs/drafts/archive/`, with current guidance in the live
dataset-selection reference.
