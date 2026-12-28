# Repository walkthrough

GraphIDS has one central model, two ways to run training, and supporting code for
data review, evaluation and reproducibility. Start by following one recording
through the model; then choose the experiment workflow you want to understand.

The central question is: **given the CAN traffic observed so far, does the current
frame come from an attacker?**

## The package map

| Location | Responsibility | Read it when you need to understand |
| --- | --- | --- |
| `graphids/data/` | Recordings, ordered caches, features and provenance | Inputs and permitted data use |
| `graphids/models/` | GraphIDS, the GRU baseline, Mamba implementations and EMA | Neural computation |
| `graphids/exp/` | One YAML-configured Lightning experiment, scheduling and tracking | Individual model runs |
| `graphids/comparison/` | Matched studies across GraphIDS, GRU and a tree baseline | The paper's comparisons and transfer assessment |
| `graphids/detection/` | Frozen model/statistical evidence, thresholds and decisions | The composite detector workflow |
| `graphids/cli/` | Terminal commands that call the owning modules | Where a command goes |
| `tests/` | Scientific and execution invariants | Expected behavior and independent checks |
| `docs/`, `archives/` | Explanations, decisions, results and preserved implementations | Research history |

`gx` and `python -m graphids` reach the same CLI. Its four command surfaces are
`gx exp`, `gx comparison`, `gx can` and `gx detector`. The root
`scripts/README.md` command catalog describes their purposes; the
[responsibility map](../responsibilities.md) gives more detail about ownership.

## Follow one recording

A recording contains CAN timestamps, identifiers, payload bytes and labels.
`data/recordings.py` defines its identity and permitted use. A reviewed manifest
declares the file and content hash, dataset, vehicle, acquisition session, and
training/validation/target role. It also records whether normality, labels and
payload lengths have been reviewed. Those declarations govern which recordings
can influence fitting and evaluation.

`data/events.py` turns recordings into reusable array caches and chronological
batches. Every physical frame remains present, including duplicates and equal-
timestamp rows. `EventRecording` reads cached arrays; `CANEventBatch` carries a
slice and its identity; `CANEventDataModule` supplies the training/evaluation
loaders. Unknown-label frames still advance history while contributing no
supervised classification loss.

Other data modules have narrower jobs. `ctat.py`, `hcrl.py` and `mirgu.py` handle
corpus-specific parsing, correspondence or ingestion. `inventory.py`,
`provenance.py` and `inspection.py` investigate identity, reuse and prior use.
`verify.py` checks that conversions preserve the data. Known reuse connections
never imply independent acquisitions or automatic approval.

## Follow one frame through GraphIDS

```mermaid
flowchart LR
    A[Current CAN frame] --> B[51 input features]
    B --> C[Mamba temporal encoder]
    C --> D[Attention over earlier CAN-ID states]
    D --> E[Classifier]
    E --> F[Attacker-frame score]
```

The current classifier core uses payload bytes, present-byte masks, identifier
bits, payload length and timing. Timing normalization is fitted using verified-
normal training traffic, stored with the model and frozen for evaluation.

Mamba carries a memory of ordered bus traffic. The graph readout adds explicit
access to the latest earlier Mamba state for each observed CAN ID. For the
sequence `A₁, B₁, A₂`, scoring `A₂` can consult saved states from `A₁` and `B₁`.
After scoring, ID A's saved state becomes the state from `A₂`. Labels and future
frames never become model inputs.

The main implementation is `models/event_graph_mamba.py`. Read these methods in
order:

1. `fields` constructs frame features.
2. `scan` and `_execute` advance the sequence and carry state.
3. `_graph_aggregate` and `_readout_batched` read earlier ID states and produce
   classifier output.
4. `training_step` computes losses and updates parameters.

Numerical history carries across chunks and optimizer updates, with independent
state per recording. Backpropagation stops at chunk boundaries. The core preset
uses 16,384-frame chunks and 65,536-frame optimizer windows; the latter accumulate
several truncated gradients. State resets between recordings and training epochs.

The model scores observed frames. Incident alarms and detection during complete
bus silence need separate definitions. See the
[model explanation](graph-mamba-events.md) for feature dimensions, the three-frame
example and training details.

## Choose a training workflow

There are two training paths. They share the GraphIDS implementation, with
different execution loops and output contracts.

| | YAML experiment | Matched comparison |
| --- | --- | --- |
| Command | `gx exp …` | `gx comparison …` |
| Configuration | Experiment YAML | Study JSON |
| Execution | `exp/run.py`, using Lightning | `comparison/training.py`, using explicit loops |
| Purpose | Run one configured model | Compare methods under a shared protocol |
| Models | Configured GraphIDS variant | Histogram gradient-boosted trees, GRU, GraphIDS and configured controls |

For one Lightning experiment, follow:

```text
experiment YAML
    → exp/config.py: expand inheritance and validate settings
    → exp/slurm.py: schedule the launch
    → exp/run.py: build data, model, callbacks and Trainer
    → Lightning fit/test
    → checkpoints, scores and saved run journal
```

`gx exp launch` executes directly in its current process; on this HPC it belongs
inside an allocation. `gx exp submit` wraps that launch in a Slurm job.

For the paper's matched comparisons and frozen transfer assessment, follow:

| Comparison module | Job |
| --- | --- |
| `study.py` | Freeze configuration, inputs and source identity; construct/load models |
| `training.py` | Fit each method under the declared study |
| `execution.py` | Score recordings and publish aligned predictions |
| `reporting.py` | Validate and summarize source results and replay receipts |
| `assessment.py` | Assess locked models on reviewed target recordings |
| `uncertainty.py` | Calculate paired acquisition-group uncertainty |
| `audit.py` | Trace transfer inputs and replay frozen checkpoints |

`data/frame_features.py` supplies the comparison's causal CPU features;
`EventGraphMamba.fields` constructs the corresponding tensor inputs. Independent
parity tests protect their agreement. See the
[shared-model comparison guide](shared-vehicle-comparison.md).

## Identify the current model configuration

Start with
`configs/experiments/graph_mamba_events_classifier_core.yml`. It inherits
`graph_mamba_events_source.yml` and overrides the base to select classifier-only
execution. The base also contains the historical auxiliary payload settings, so
read the expanded configuration when checking actual values. Component defaults
live in `models/config.py` and `data/config.py`.

Retained variants explain part of the model's size. The current core uses payload
bytes as inputs and trains the attacker-frame classifier. Full execution also
supports an auxiliary payload predictor. EMA maintains separate averaged weights.
Supported schemas and execution modes preserve retained checkpoint contracts.
The Mamba reference implementation supports readable independent checks; the
official backend provides accelerated execution.

The public `test_dataloader` currently uses the same `val_query` role as source
validation. A `test` command therefore does not establish an independent test
population. Target assessment uses its own reviewed roster and protocol.

## Understand the detector workflow

`detection/` assesses frozen systems combining classifier scores and statistical
evidence, including timing deviations, ID novelty and payload likelihoods.

| Module | Responsibility |
| --- | --- |
| `profiles.py` | Statistical scores from frozen profiles |
| `policy.py` | Thresholds, decisions and false-positive budgets |
| `parallel.py` | Supported parallel/additive timing rules |
| `io.py` | Evidence and decision publication/validation |
| `assessment.py` | Admission, normal-only calibration and evaluation |

The current command is `gx detector prepare`, `calibrate` or `evaluate`, followed
by the required system, roster and output options. Source candidate search and
profile-building workflows are archived; current assessment consumes existing
frozen systems and profiles. See the
[detector guide](independent-detection.md) for its distinct protocol.

## Locate outputs and historical results

Large datasets, caches, checkpoints and experiment outputs generally live outside
Git on lab storage. `graphids/paths.py` defines environment-based output defaults;
individual recipes also retain explicit reviewed data/cache paths.

Lightning runs save a resolved configuration, checkpoints, scores and an
authoritative `.graphids/` journal. Comparison studies save their frozen study
description, timing tables, model artifacts, scores and reports. MLflow provides
tracking, export and result access. `evaluation.py` owns packed frame-score
coverage; `metrics.py` owns shared exact AP/AUC calculations.

Hashes and source snapshots connect each reported result to its inputs,
configuration and implementation. Historical results need their matching frozen
runtime. Archives retain retired implementations with their tests and recipes.
Tests protect causal predictions, complete frame coverage, independent numerical
calculations, training-only fitting and checkpoint resume; see the root
`tests/README.md` invariant map.

## First reading pass

1. Read the [model explanation](graph-mamba-events.md), especially its three-frame
   example.
2. Inspect the classifier-core YAML and its source base.
3. Read `Recording`, `CANEventBatch` and `CANEventDataModule`.
4. Follow the four model method groups listed above.
5. Read `comparison/study.py` → `training.py` → `execution.py` to understand the
   reported experiments.

These commands inspect help and configuration without loading recording data or
starting training:

```bash
.venv/bin/python -m graphids --help
.venv/bin/python -m graphids comparison --help
.venv/bin/python -m graphids exp config configs/experiments/graph_mamba_events_classifier_core.yml
```

The config command expands inheritance and calls `build_run()` for the same
built-in model/data, representation and device checks as launch preparation.
It prints the experiment envelope with placeholders and omitted defaults
preserved. Custom class-path components remain unconstructed; their constructor
checks, data availability and runtime dependencies are checked during execution.

Read the root `NEXT_STEPS.md` for the current execution constraint.
That handoff records pending validation and the current compute-budget boundary.
