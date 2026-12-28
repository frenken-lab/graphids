# Repository readability audit — December 18, 2026

The repository's clearest next simplifications are at its entry points: make
configuration inspection reach the same validation boundary as launch, expose
the declared source-study methods through the CLI, align result queries with
current run identities, and separate active documentation from history. These
changes offer more immediate value than splitting the largest scientific files.

The requested walkthrough is saved in
[reference/repository-walkthrough.md](../reference/repository-walkthrough.md),
linked from the root README, documentation home and site navigation. That
documentation is the only applied change in this audit, along with its links
and a short handoff reference. The code recommendations below remain unapplied.

## Scope and evidence

Review covers the current uncommitted checkout after the acquisition-group
consolidation, starting from Git head `b424936`. It follows CLI registration,
experiment composition/construction, comparison configuration/training,
tracking/result queries, model/data ownership and the published navigation.
AST parsing counts 58 nonempty Python modules under `graphids/`, totaling 11,943
physical lines, including comments and docstrings. These are size observations,
not complexity or removal targets. The largest module is
`models/event_graph_mamba.py` at 1,151 lines; `data/events.py` has 646 lines and
`comparison/training.py` has 377.

Pre-edit source and static receipts are retained outside Git:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/repository-readability-audit-20261218T211023Z/
```

`before-source.tar.gz` preserves all 428 pre-existing checkout files, including
uncommitted changes and five untracked archive/documentation files. `before.json`
records hashes, Git head, initial status and diff. Findings are source-level
observations, not executed failure reproductions. No pytest, Slurm operation,
numerical work, data conversion, model loading or MLflow query is performed.

## Ranked recommendations

| Priority | Change | Practical benefit | Verification needed |
| --- | --- | --- | --- |
| High | Add launch-boundary validation to config inspection | One reliable way to check a recipe before scheduling | Metadata CLI failure cases; preserve inspection output and lazy imports |
| High | Expose the four declared source methods through training CLI | Repeat/control recipes become runnable through the supported interface | CLI dispatch coverage; preserve three-model locked assessments |
| Medium | Align result-query defaults with `pooled_can` runs | Current source fits become discoverable without knowing historical query defaults | Isolated tracking fixture; preserve historical datasets and metric fallbacks |
| High for readability | Separate active navigation from historical references and correct stale ownership statements | Readers can follow a single current path | Docs lint/build and source cross-checks |
| Medium | Shorten the current handoff while preserving its history | Current constraints and next actions are visible immediately | Historical archive/hash and link checks |
| Low | Inline CLI-only result presentation wrappers | Fewer indirections in a small query path | Preserve JSON rows and ordering |

### Configuration inspection stops before component validation

`graphids/cli/exp.py:33–39` implements `gx exp config` by calling
`ExperimentConfig.from_yaml(...).model_dump(...)`. The experiment's `config`
field is a dictionary (`exp/config.py:249`); `from_yaml` expands inheritance,
normalizes missing mappings, adds Git identity and validates that envelope
(`exp/config.py:332–340`). It does not call `build_run`.

Built-in model/data validation lives in `RunPayload.validate_components`
(`exp/config.py:157–178`), reached through `build_run`. Representation agreement
and single-device/node checks also occur on that construction path. As a result,
source inspection shows that a nested setting such as `model.width: 0` can remain
unchecked by the config command even though the model's typed configuration
rejects it at launch construction. This example was not executed.

Recommendation: have the config command construct and validate the same run
metadata used by launch, without building components or accessing recordings.
Keep its current envelope JSON shape for existing consumers; offer a separate
resolved view if expanded component defaults are needed. Keep class-path
construction lazy and document the extent of inspection for custom components.
Use one validation boundary rather than adding handwritten checks to the CLI.
When comparing inspection receipts, separate injected `git_sha` from settings.

Prospective checks: invalid model width, classifier/payload weight mismatch,
representation mismatch and multi-device settings must fail during inspection;
all four retained presets must still pass. Block Torch/Lightning imports during
inspection. No such checks are executed in this audit.

### The training CLI omits a declared source method

`comparison/study.py:18` permits `graph_mamba_no_graph` alongside the three
primary methods. Both `shared_vehicle_repeats_v1.json` and
`shared_multicorpus_v1.json` explicitly request it. `build_neural` implements the
control, `execution.py` recognizes it and retained tests train it through the
library. However, `cli/comparison.py:24–27` defines a separate three-value enum,
and `train` uses that enum for `--method` at line 80. The supported CLI therefore
cannot select this declared source-control method.

Recommendation: make training's method vocabulary agree with the study schema
and remove the independently maintained incomplete list. Keep metadata needed
for CLI discovery import-safe. Preserve an explicit three-method subset for
locked target assessment and the transfer audit; simply widening the enum shared
by `train` and `assess` would also widen the latter's interface. The audit's
three-method constant is a protocol boundary, not an accidental duplicate.

Prospective checks: CLI training dispatch accepts every declared source method,
rejects unknown methods and still enforces allocation admission; locked assessment
and uncertainty coverage remain the original three methods. Do not train a model
merely to verify argument dispatch.

### Result defaults omit the current run dataset

`cli/exp.py:188` defaults result queries to `hcrl_sa` and `set_01` through
`set_04`. All four retained experiment YAMLs resolve to `dataset: pooled_can`.
`tracking.py:77` creates experiment names from `run.dataset` and `run.stage`,
while `results.py` searches only the requested datasets. Thus a result query
without `--dataset` does not search the dataset used by today's retained presets.
The default `any` view also filters phase `test`, while the source presets fit.

Recommendation: include the current pooled dataset in defaults and show the
appropriate fit view in current documentation. A current-source query should be
explicit about `--view graph_mamba --dataset pooled_can`. Keep historical
dataset selection available; changing current defaults must not rewrite old
MLflow tags or remove metric-name fallbacks. This concerns Lightning/MLflow runs;
comparison-study `report.json` artifacts retain their separate reporting path.

Prospective checks: an isolated tracking fixture containing both a pooled fit
and a historical test must support the intended views, with explicit dataset
selection and existing latest-per-variant behavior preserved. No tracking service
or database was queried here.

### Published navigation still mixes current architecture and history

`mkdocs.yml` places `reference/data-flow.md` and `reference/orchestration.md`
under Architecture. The latter labels itself historical. The former describes
`temporal`, PyG `TemporalData`, vocabulary remapping and split masks, then points
readers to the retired snapshot model as the current path. Today's active
representation is `can_event` and its ordered-cache path is in
`reference/data-architecture.md`.

Other concrete drift compounds this confusion:

- `api/cli.md:25` says `__main__.py` imports each command module. Registration
  actually lives in `cli/app.py`.
- `reference/config-architecture.md:170–180` lists six experiment implementation
  modules, omits `provenance.py` and assigns source snapshots to `slurm.py`.
  The earlier helper move is described correctly elsewhere on that same page.
- `reference/graph-mamba-events.md:159` says BCE graph benefit is unmeasured,
  although the same page links completed matched BCE graph controls and the
  December 15 record reports their descriptive results. Completed source
  controls should be distinguished from independent superiority claims.

Recommendation: keep the new walkthrough as the short entry point and
`responsibilities.md` as the ownership reference. Move navigation entries for
retired flows into Historical and archives, label their links clearly and point
to the active flow from them. Correct current reference/API statements without
rewriting dated empirical evidence. Link detailed storage/configuration material
from the relevant workflow instead of requiring a reader to traverse every map.

The strict site build passes, but reports existing links to excluded empirical
notes/drafts, including the assessment link on the documentation home. Those
files are intentionally absent from the generated site. Use repository links
for preserved evidence outside the published documentation, or make its intended
availability explicit; a successful build alone does not make those links useful
to a site reader.

### The current handoff carries 370 lines of history

Before this audit, `NEXT_STEPS.md` had 370 lines. Its opening describes current
budget constraints and consolidation, but later sections include older handoffs,
completed assessments, historical follow-ups and original review plans. The local
documentation lifecycle calls for a short current-session handoff and dated
historical records.

Recommendation: preserve an exact copy of the existing handoff in a separately
hashed archive, then keep the live file focused on constraints, the working-tree
state, pending validation and a short ordered next-action list. Link the existing
dated records for completed work. Preserve the distinction between parked
`b424936` baseline validation and current-checkout validation. This is a future
editorial change; this audit only adds a short link to its report.

### Small result wrappers add unnecessary hops

`exp/results.py:161–170` contains `result_rows_as_json`, a one-line list of
`row.flat()` calls, and `sort_rows`, whose only production caller uses its default
dataset ordering. Static search finds both imported only by `cli/exp.py`; no
retained test calls either wrapper directly, and the alternate variant ordering
has no caller.

Recommendation: place the simple flattening and required sort directly in the
CLI, retaining the domain-owned `ResultRow.flat` and query functions. Remove the
unused sorting option if that interface is retired. This is a minor reduction;
it should follow the user-facing command mismatches above and does not justify
a new presentation framework.

## Boundaries to retain

The two training paths have distinct purposes: Lightning owns configured model
training, auxiliary objectives, EMA and epoch-boundary resume; comparison's
explicit loop owns matched cross-method studies and its own selected-checkpoint
format. Merging them now would change more than organization and require funded
numerical/checkpoint validation. The walkthrough makes this separation explicit.

Keep independent CPU/tensor features and numerical oracles, reference/accelerated
Mamba checks, exact source/input/score hashes, physical-row coverage, acquisition
closure and protocol-specific admission. Repeated validation at distinct artifact
boundaries is not sufficient evidence of redundant work. Keep payload training,
EMA, supported model/representation schemas and detector allocation semantics as
required by the checkpoint inventory.

Do not split the largest model class merely to reduce its line count. Its state,
scientific computation, Lightning lifecycle and resume contract are coupled.
Further separation needs a concrete readability benefit, a compatibility design
and executed parity/resume checks. No numerical code retirement is recommended
before the pending current-checkout validation.

## Validation limits

The new walkthrough, links and audit are documentation changes. Static source
inspection, snapshot preservation, documentation symbol/navigation checks and
whitespace checks are recorded in the execution directory. Production, tests,
experiment recipes, dependencies and the five pre-existing untracked files remain
byte-identical to the pre-edit snapshot. Existing read-only checkers verify the
121 historical evidence hashes and original 416-file frozen runtime.

Documentation lint passes with 12 directive targets and 135 Markdown files;
`mkdocs build --strict` and `git diff --check` pass. The generated site is written
only to the new execution directory. The build's informational notices about
excluded historical targets are retained as an audit finding above.

No runtime behavior or scientific result is established here. All code findings
need their stated checks when implemented; pytest, numerical parity and the full
transfer-input audit remain pending under the existing compute constraint.
