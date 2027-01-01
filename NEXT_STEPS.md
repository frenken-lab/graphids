# Current work

Updated: 2027-01-01.

## Execution constraint

The owner has deferred Slurm work because the compute budget is exhausted.
Do not retry submissions or run numerical work or pytest on the login node.
Continue static cleanup. Runtime validation and the frozen-transfer input audit
remain pending; do not simplify numerical paths before that validation.

## Working-tree state and validation

The work branch is consolidated into `main`, retaining its current code and
paper alongside the earlier main-branch study records. The
[merge record](docs/empirical-notes/2026-12-28-main-consolidation.md) identifies
the preserved history and archived previous-main runtime. Runtime validation
remains pending under the existing execution constraint.

The classifier core is the implementation baseline. Completed source repeats,
pooled CTAT + HCRL training and the frozen CAN-MIRGU assessment are recorded in
[publication completion](docs/empirical-notes/2026-12-15-publication-completion.md)
and the [assessment record](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md).
The [paper](docs/drafts/paper.typ) is a research draft; venue and author metadata
and submission preparation remain unfinished.

Current cleanup includes module/CLI consolidation, source-only detector helper
retirement, shared acquisition grouping, dependency pruning, removal of stale
reference/proposal documents and inlining of CLI-only result presentation helpers.
Recent cleanup makes `ExperimentConfig.build_run` use the YAML's declared name,
stage and settings, retaining only the output-directory override. Its callers
and existing tests use that simpler API; Slurm script construction now reads in
execution order. Config inspection now uses that launch-validation boundary
while keeping its experiment JSON output. Source training shares all four method
names with study configuration; the assessment CLI retains its original three.
Result queries default to the fit view and include `pooled_can`, with historical
test views/datasets still selectable. Regression tests have been added for these
interfaces. Ruff lint/format, AST parsing, documentation lint and the strict site
build pass; test execution remains pending under the compute constraint. See the
[repository walkthrough](docs/reference/repository-walkthrough.md) for current
ownership and [archive inventory](archives/README.md) for retired implementations.
Dated empirical notes retain the completed investigations and receipts.

The [January 1 helper cleanup](docs/empirical-notes/2027-01-01-helper-consolidation.md)
moves recording digest ownership to recording metadata, replaces the detector's
JSON wrapper with direct strict atomic publication, and annotates CLI/helper
interfaces. Model files and the independent cache verifier remain byte-identical
to the pre-cleanup checkout. This adds static verification only; the runtime
validation gate below remains unmet.

Static checks do not establish numerical parity, checkpoint compatibility or
runtime correctness. The December 15 result of 290 CPU tests applies to that
implementation, **not the current working tree**. Current-checkout tests,
checkpoint loading/resume, dependency installation verification and the full
input audit remain unrun.

A parked isolated validation job targets **`b424936`**, not the current checkout:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/dependency-checkpoint-audit-20261216T211948Z/baseline-validation/validate.sbatch
```

When compute is funded again, validate that baseline and the current checkout
separately, then follow the staged
[transfer-input audit](docs/empirical-notes/2026-12-16-transfer-input-audit.md).
Keep frozen runtimes and the shared environment unchanged; use an isolated
environment for dependency installation checks.

## Model refactor: baseline required

The agreed research-code refactor preserves APIs, parameter/buffer names,
initialization order and checkpoint formats. Numerical extraction must follow
passing CPU and official-backend baselines. Compute is still deferred, so that
gate is unmet and the three helper modules have not been extracted.

Completed preparation adds type annotations and tensor-shape/state documentation
to the model interfaces. An AST comparison against the frozen pre-edit source
confirms unchanged computational bodies in all seven model modules. Ruff,
documentation and syntax checks pass; these are static checks only.

The current working-tree snapshot, dependency inventory, static receipts and
unsubmitted `cpu-baseline.sbatch` / `gpu-baseline.sbatch` jobs are saved at:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/model-research-refactor-20261226T174707Z/
```

Those jobs verify the frozen source/environment, run the CPU suite including
synthetic resume tests or the relevant GPU model cases, and retain JUnit reports
and generated checkpoint identities. Neither job has been submitted. Once funded,
require both baselines to pass, then capture numerical compatibility fixtures
before extracting `event_features.py`, `event_readout.py` and
`event_objectives.py`. Keep parameter ownership and Lightning/state/checkpoint
orchestration on `EventGraphMamba`; require parity and resume checks afterward.

## Next actions

1. **Audit poor frozen transfer before proposing another experiment.** Trace
   timestamps, identifiers, payload lengths, physical frame order, features,
   timing transforms, label polarity and score direction from source to target.
   Preserve the original assessment and disclose any corrected execution
   separately. The frozen assessment archive is at:
   `/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/mirgu-frozen-assessment-20261215T205750Z/`.
2. **Resolve acquisition and normal-exposure evidence.** All 37 CAN-MIRGU files
   remain one conservative uncertainty group. Independent acquisition confidence
   intervals and separate normal calibration/evaluation remain unavailable.
   Missing reuse links do not establish independence. Document missing evidence
   when retained publisher material cannot resolve it.
3. **Review paper claims and venue requirements.** Keep mixed source rankings
   and poor external transfer prominent. Do not claim statistical superiority,
   identifiable make/model generalization or incident alarms per hour.

Further model development or calibration needs a new prospectively declared
selection/evaluation boundary and locked plan. CAN-MIRGU outcomes are already
observed. ROAD remains unapproved and unscored. The detector-composition roster
remains empty; its historical source studies do not approve independent traffic.
