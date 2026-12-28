# Message-preserving graph–Mamba

The model scores individual CAN frames for attacker origin. Each frame supplies
payload, identifier and timing features to a shared Mamba encoder. A causal
attention readout retrieves the latest earlier representation for each observed
CAN ID, then a classifier scores the current frame. All observed frames enter
in physical recording order, including duplicates and equal-timestamp rows.

The current implementation baseline is the **classifier core**. Raw payload bytes
remain inputs; the auxiliary payload predictor is omitted. Its configuration is
`configs/experiments/graph_mamba_events_classifier_core.yml`.

## Architecture

```text
Current CAN frame
      │
      ▼
51 features: bytes, masks, ID bits, length, timing
      │
      ▼
Input projection → two residual Mamba blocks → current temporal state h
      │                                             │
      │                      latest earlier state per ID
      │                                             │
      └──────────► causal attention ◄────────────────┘
                         │
                         ▼
              gated residual + layer norm
                         │
                         ▼
                  linear classifier
                         │
                         ▼
                attacker-frame score

After scoring: replace the current ID's memory with h.
```

Mamba processes the whole bus sequence, so its state already includes earlier
frames from other IDs. The graph provides explicit access to the most recent
state for each ID. It uses learned attention over all preceding ID nodes;
there is no supplied correlation graph or iterative graph-convolution stack.
The graph readout does not feed back into Mamba.

### Three-frame example

Let the incoming sequence be `A₁, B₁, A₂`, where the letter is the CAN ID and the
subscript counts that ID's appearances. Let `h₁, h₂, h₃` be their Mamba outputs.

| Frame | Temporal input history | Graph memory read for classification | Memory after scoring |
| --- | --- | --- | --- |
| A₁ | A₁ | Empty; zero aggregate | A: h₁ |
| B₁ | A₁, B₁ | A: h₁ | A: h₁, B: h₂ |
| A₂ | A₁, B₁, A₂ | A: h₁, B: h₂ | A: h₃, B: h₂ |

The classifier can use the current frame, including its payload. The graph memory
contains only earlier states: A₂ never retrieves h₃ as its own historical node.

## Inputs and fitted timing

| Feature group | Fields | Meaning |
| --- | ---: | --- |
| Payload | 8 | Observed byte values divided by 255 |
| Byte masks | 8 | Which byte positions are present |
| Identifier | 29 | All available numeric CAN-ID bits |
| Length | 1 | Observed byte length divided by eight |
| Bus timing | 2 | Elapsed recording time and preceding bus gap, in seconds |
| Same-ID timing | 3 | Normalized preceding gap, fitted-ID support, first occurrence |
| Total | 51 | One feature vector per physical frame |

Timing tables are fitted only from verified-normal training queries, pooled
across source vehicles by default. They use a log transform, robust median/IQR
scaling and a frozen upper clip. Supported IDs have individual tables; other IDs
use pooled gap statistics. A first occurrence has no preceding gap. The tables
are stored in checkpoints and are never updated by evaluation traffic.
Detailed sampling and fallback rules are in the methodology appendix.

Raw timestamps remain FP64 in caches; elapsed and gap values convert to model
precision at projection. Recording names, roles, labels and source interfaces
are excluded from learned features. The optional vehicle-local timing variant
uses vehicle metadata only to select fitted statistics. Equal numeric IDs are
not assumed to have equal semantics across vehicles.

## State and training

Two memories serve different purposes:

| State | What carries forward | Reset and gradient boundary |
| --- | --- | --- |
| Mamba | Convolution and selective state per layer, across the ordered bus | Independent per recording; detached after each training chunk |
| Graph | Latest earlier Mamba state per observed CAN ID | Independent per recording; detached after each training chunk |

The core preset uses width 128, two Mamba-1 layers, dropout 0.1 and ordinary BCE
on known-label frames. Unknown-label frames advance history without contributing
supervised loss. AdamW uses constant learning rate 1e-4, weight decay 0.01 and
norm-one gradient clipping. The preset specifies 100 epochs, one GPU and FP32.

A **16,384-frame chunk** bounds backpropagation. Numerical histories carry across
chunks and optimizer updates. A **65,536-frame optimizer window** accumulates
several truncated gradients using the window's eligible-label count; it does
not make a 65,536-frame differentiable sequence. Short tails use their actual
counts. Histories reset at recording boundaries and at each new training epoch.

The sequence advances once per observed frame. Physical timing is an input;
Mamba's learned selective step is not the measured bus gap. No intermediate
updates or predictions occur during silence. Frame labels and metrics therefore
do not establish suppression detection or incident-level recall.

### Code reading order

| Entry point | Responsibility and shapes |
| --- | --- |
| `CANEventBatch` in `graphids/data/events.py` | A chronological slice of T frames and its source identity |
| `EventGraphMamba.fields` | Frame fields → `[T, 51]` observations and `[T, 35]` headers |
| `EventGraphMambaState` | One recording's physical-row position, per-layer convolution/SSM caches and preceding CAN-ID states |
| `EventGraphMamba.scan` | B independent, equal-length streams plus states → B outputs and following states |
| `mamba_chunk` in `graphids/models/mamba_chunk.py` | `[B, T, 128]` sequence and carried convolution/SSM caches |
| `_graph_aggregate`, `_readout_batched` | Preceding-ID attention, gate and classifier; logits `[T]` per stream |
| `loss_sums`, `batched_loss_sums`, `losses` | Classification and eligible normal-byte sums/counts → separately normalized, weighted objective |
| `training_step` | Objective-normalized gradient accumulation and one eligible optimizer update |
| `EventScores` in `graphids/evaluation.py` | Row-aligned predictions, coverage checks and exact metrics |

The scientific path is frame features → temporal recurrence → causal readout →
objective reductions. Learned layers and fitted timing buffers are registered
directly on `EventGraphMamba`; Lightning hooks own training, publication and
checkpoint lifecycle. `CausalGRU` is the separate 51-field comparison baseline.
`ReferenceMamba` exposes the diagnostic recurrence, while `ParameterEMA` carries
parameter shadows independently of fitted buffers and recording history.

`forward` is stateless and accepts a physical slice. Use `scan` with explicit
state for differentiable continuous history, or `stream` in evaluation mode for
one recording without gradients. A continuation must match recording/source,
next physical row and chronological time. Node and graph-work capacity failures
raise errors; no IDs or frames are silently discarded.

## Variants and evidence

| Variant | Execution and objective | Evidence available |
| --- | --- | --- |
| Historical joint model | Full execution; BCE plus normal-only categorical byte loss | Completed source-selection fits and three-seed graph controls |
| Historical classifier-only objective | Full execution; payload loss weight zero, payload computation retained | Completed seed-42 source-selection fit |
| Stripped classifier core | `classifier_only`; BCE; no payload head or forecast-only history | Completed three-seed CTAT comparison and BCE graph controls, pooled CTAT + HCRL fit, and poor frozen CAN-MIRGU transfer |
| Optional EMA core | Separate live and parameter-averaged evaluation states | Implementation checks; quality benefit unmeasured |
| Fixed ID-novelty rule | Saved-score OR decision using frozen vehicle-local normal-training ID sets | Reused-source diagnostic; requires a known-vehicle profile |

The historical weight-zero control and stripped core are distinct implementations.
Omitting payload-head initialization changes RNG consumption, so bounded common-
tensor parity does not establish identical full-training trajectories. Cross-mode
checkpoint resume is rejected. Existing checkpoints retain their original mode.
The [shared-model source comparison](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-11-shared-model-comparison.md)
measures the current core with a common comparison loop. The
[completed repeats](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-publication-completion.md)
add matched BCE graph-on/off controls. Neither establishes training equivalence
to the historical weight-zero control. The
[frozen external assessment](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md)
reports poor transfer; independent normal calibration remains unavailable.

The historical payload predictor uses preceding bus/ID states and the current
header, excluding the current payload. Only valid bytes from verified-normal
training captures train that objective. Its anomaly NLL is a separate score,
not an attacker-origin probability. The core retains payload as a classifier
input while removing this predictor.

Graph-disabled controls replace attention/gating with pointwise normalization.
Completed joint-objective controls improve selected non-DoS and macro AP with
graph context across three seeds, while no-graph late stability is better.
Completed BCE-only source controls have mean non-DoS AP 0.650178 with graph
context and 0.617685 without it across three seeds on reused CTAT selection.
An independent graph-context benefit remains unmeasured. See the
[publication-control record](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-11-23-ctat-publication-controls.md)
and [novelty/EMA reference](event-novelty-and-ema.md).

## Evaluation and artifacts

Each run selects its earliest maximum aggregate source-validation classifier AP.
Subgroup metrics use that same checkpoint. AP is exact, with tied scores grouped;
family, recording, non-DoS and normal-exposure breakdowns accompany aggregate AP.
The public `test_dataloader` currently uses the same `val_query` role. A `test`
command does not create an independent test population.

Model selection and diagnostic threshold fitting have reused source validation.
The frozen CAN-MIRGU assessment admits the three locked individual classifiers;
the separate detector-composition roster remains empty. All 37 CAN-MIRGU files
share one conservative acquisition group, so acquisition confidence intervals
are unavailable. Independent normal calibration and evaluation exposure remain
unresolved.
See the paper's evaluation protocol and readiness audit, linked from the root
`NEXT_STEPS.md`.

Scores are indexed by recording/source, physical row, timestamp, ID and label.
Complete row coverage is required before publication. Core score indices list
only the classification head; unavailable payload fields are NaN/unsupported.
The FP64 packed format and historical readers remain compatible. Retention keeps
selected/latest full predictions and every epoch's summaries. Checkpoints retain
fitted timing, source/configuration identities and RNG state; resume is supported
at complete epoch boundaries.

## Verification and reproduction

Inspect the inherited core configuration without opening data or launching work:

```bash
gx exp config configs/experiments/graph_mamba_events_classifier_core.yml
```

This expands the preset chain; omitted component defaults are defined in their
owning `config.py` modules. A resolved view and the chain are documented in
[configuration](config-architecture.md#inspect-the-classifier-core).
Run-specific `resolved-run.yml` preserves the executed configuration.
Historical experiments require their own frozen source and settings.

Use tests inside a CPU Slurm allocation:

```bash
python -m pytest -q -m 'not gpu and not slurm'
```

Existing tests cover causality, chunk/state continuity, independent numerical
oracles, logits/gradients, coverage, capacity failures and checkpoint resume.
For a separately justified new fit, use `gx comparison benchmark` and the
retained reference/CUDA numerical tests inside an allocation. The earlier
combined gate launcher is preserved with its original source in the workflow
archive; it does not replace a learning-quality study.

Detailed historical commands, performance measurements and receipts are retained
in the [previous event reference](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-02-event-reference-history.md).
The retired snapshot implementation is preserved in the
[verified source archive](snapshot-archive.md).
