# GraphIDS

GraphIDS studies frame-level CAN bus intrusion detection with a shared Mamba
encoder and a causal attention readout over CAN identifiers.

Each CAN frame becomes a feature vector containing its payload, identifier and
timing. Mamba processes frames in bus order. The graph readout retrieves the
latest earlier representation for each observed CAN ID, and a classifier scores
the current frame. Every observed frame is retained.

The supervised target is **attacker-origin frames**. Frame scores alone do not
measure incident detection, and no score is produced during complete bus silence.

## Start here

- [Repository walkthrough](docs/reference/repository-walkthrough.md): follow a
  recording through the model and choose between the experiment workflows.
- [Model explanation](docs/reference/graph-mamba-events.md): architecture, a
  three-frame example, state and training.
- [Module map](docs/responsibilities.md): where data, model and execution live.
- [Command-line tools](scripts/README.md): the shared `gx` interface and three maintenance scripts.
- [Independent detector pipeline](docs/reference/independent-detection.md): complementary controls, total-FP budgets and locked assessment.
- [Shared-model comparison](docs/reference/shared-vehicle-comparison.md): pooled histogram, causal GRU and GraphIDS with separate transfer conditions.
- [Current work](NEXT_STEPS.md): next deliverables and the evaluation blocker.
- [Paper drafts](docs/drafts/README.md): methodology, results and evidence.
- [Documentation site](https://frenken-lab.github.io/graphids/).

## What has been measured

| Variant | Available evidence |
| --- | --- |
| Historical joint classifier/payload model | Completed source-selection fits and three-seed graph controls |
| Historical classifier-only objective | Completed source-selection fit; full architecture still computes payload predictions |
| Stripped classifier core | Completed three-seed CTAT comparison and graph-disabled control, pooled CTAT + HCRL fit, and frozen CAN-MIRGU point assessment with poor transfer |
| EMA classifier | Implementation checks; training-quality benefit unmeasured |
| Fixed vehicle-profiled ID-novelty rule | Saved-score source-validation diagnostic |

The classifier core is the current implementation baseline. The results manuscript
reports historical variants separately. The [completed source repeats](docs/empirical-notes/2026-12-15-publication-completion.md)
have mixed rankings: mean non-DoS AP is 0.650178 for GraphIDS and 0.671475 for
GRU. Validation has been used for model selection and diagnostic thresholds;
the public test loader currently reuses that validation role.

The [frozen CAN-MIRGU assessment](docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md)
covers 37 recordings and 121,028,289 frames. GraphIDS non-DoS AP is 0.001419,
with 75.0383% benign-frame false positives at its source threshold. This is a
bounded external-dataset point result. Unresolved sessions leave one conservative
uncertainty group; acquisition confidence intervals, independent normal
calibration and operational false-alarm performance remain unmeasured.

The [December 4 provenance review](docs/empirical-notes/2026-12-04-evaluation-provenance-review.md)
resolves the vehicle conflicts and identifies additional upstream normal-log
leads. Acquisition lineage and prior-use checks still prevent cohort approval.
The [December 12 follow-up](docs/empirical-notes/2026-12-12-transfer-assessment-review.md)
adds file-bound historical input declarations and ROAD ingestion checks; its
assessment roster remains unapproved.

## Install and inspect

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --extra dev
uv run gx --help
uv run gx exp config configs/experiments/graph_mamba_events_classifier_core.yml
```

The last command expands inheritance, validates built-in components and launch
metadata, and prints the experiment settings. Inspection does not construct
components or open recording data; custom class-path constructors remain lazy.
Model defaults are defined in `graphids/models/config.py`; data defaults are in
`graphids/data/config.py`.
For the pinned official CUDA backend, install the optional Mamba dependencies
in the compute environment with `uv sync --extra dev --extra mamba`.
See [runtime compatibility](docs/reference/pytorch-compat.md).

## Reproduction workflow

The presets refer to lab-hosted reviewed manifests and caches; raw data and
trained weights are not bundled. Supply approved local manifest/cache paths
through a child experiment YAML, then inspect it with `gx exp config`.
See [configuration](docs/reference/config-architecture.md) for inheritance.

For manuscript inspection, compile the drafts from their checked-in evidence
using the commands in the [paper guide](docs/drafts/README.md). Historical fits
also retain frozen source and configuration identities in their evidence records.
Re-running today's classifier core does not reproduce those historical training
trajectories.

New experiments use a [bounded CUDA gate](docs/reference/graph-mamba-events.md#verification-and-reproduction)
before a separately justified fit. Current work audits the frozen transfer inputs;
further development requires a new declared evaluation boundary. CAN-MIRGU has
already been observed. ROAD remains unapproved and unscored.

## Development

Follow the [research code conventions](docs/reference/research-code-style.md).
On the lab HPC, run tests inside a Slurm compute allocation:

```bash
python -m pytest -q -m 'not gpu and not slurm'
ruff check graphids tests scripts
```

Documentation builds use `requirements-docs.txt`. The retired snapshot model is
preserved in the [verified archive](docs/reference/snapshot-archive.md).
