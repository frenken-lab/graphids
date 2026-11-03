# Vehicle-scoped timing-normalizer ablation — November 2, 2026

## Implementation and interpretation

The vehicle-scoped input ablation is implemented and evaluated alongside a fresh
pooled control. **Retain the schema-2 pooled default.** Scoped normalization
improves double-attack ranking but does not improve aggregate or recording-macro
AP, weakens force-neutral and lowers payload ranking in this paired pilot.

The preceding diagnostic found double-attack control AP 0.627940 vehicle-local
versus 0.019165 pooled on identical supported rows, while removing clipping
changed no scored attack positives and worsened aggregate AP. This experiment
changes normalization scope in the neural model while retaining clipping, raw
observations, architecture dimensions, initialization seed, objectives and budget.

New opt-in preset:
[graph_mamba_events_vehicle_scope_source.yml](../../configs/experiments/graph_mamba_events_vehicle_scope_source.yml).
It extends the selected preset, setting model `schema_version: 3` and
`timing_scope: vehicle`. Representation schema stays 2; caches retain their
existing identity and every physical row. Input/header widths remain 51/35 and
the trainable parameter count does not grow.

## Normalizer and state contract

- Fit only reviewed, verified-normal `train_query` captures. No reference-role,
  attack-training, validation or target observations fit statistics.
- Each fitted vehicle gets independent per-ID scale, log median, IQR and clip,
  using the existing at-most-65,536-row sampling and 32-pair minimum support.
  Sparse/unseen IDs on a known vehicle use that vehicle's pooled same-ID-gap
  distribution, or bus-gap distribution if no training predecessor pair exists.
  Their ID-support indicator remains false.
- Unprofiled vehicles use exactly the original source-pooled lookup, with its
  per-ID and pooled-gap fallback rules. This is a declared fallback, not proof
  that equal numeric IDs have equal semantics on a new vehicle.
- Nonempty `CANEventBatch.vehicle` is provenance for statistic selection, never
  an observation feature or learned embedding. Materialization already binds the
  vehicle in recording metadata. Batch slicing, device movement and workers keep
  it; stream continuation rejects a vehicle change.
- Unknown labels and attacks advance chronological observation history as before.
  They never update fitted buffers. First-seen timing remains zero with the
  original first-seen indicator. Clipping stays enabled.

Schema 3 persists canonical UTF-8 vehicle names as a byte buffer, sorted composite
`vehicle_ordinal * 2**29 + raw_CAN_ID` lookup keys, FP64 per-ID tables and FP64
per-vehicle fallback tables. Raw CAN IDs remain unchanged in observations and
graph state. Namespace keys never enter the encoder. The checkpoint input
contract binds the vocabulary digest and model configuration; loading validates
table shapes, ordering, key ranges, vocabulary and positive finite scales.
Evaluation/resume loads these buffers and does not refit.

Schemas 1 and 2 retain the pooled implementation and historical checkpoint loading.
Cross-schema resume is rejected. New scoped experiments train from scratch;
loading an old checkpoint never silently creates or replaces a profile. The
fallback is usable for an explicitly identified unprofiled vehicle, without
opening reserved target data or authorizing target-normal adaptation.

## Validation before GPU execution

The final CPU suite passes **172 tests**, with 28 compute/CUDA cases deselected.
Nine focused CPU cases cover vehicle isolation, train-only fits, numerical feature
oracles, sparse-ID and unknown-vehicle fallbacks, missing metadata, gradients,
mixed-vehicle streams, chunk equivalence, causality, corrupted tables, checkpoint
round trips and vocabulary/schema identity. An official-backend counterpart is
included in the CUDA gate.

CPU allocation **56961192** passed **eleven focused/resume cases**, including
exact optimizer/RNG resume for both pooled and scoped models. The same allocation
then audited **1,888 source rows across all 21 query recordings**, checking starts,
first-positive neighborhoods and tails against the frozen NumPy diagnostic:
maximum timing-feature difference **0.0**, **97 pooled** versus **130 namespaced
vehicle-ID tables**, and bitwise exact pooled fields for unprofiled vehicles.
This is feature correctness evidence, not a neural learning result.

## Matched comparison and frozen protocol

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-vehicle-scope-pair-20261103T014859Z/`.

Two fresh seed-42 runs share the complete source snapshot, reviewed cohort,
trainable parameter dimensions, training schedule and 25-epoch budget. Frozen
expanded configs differ only in scope/schema and experiment/output identity.
Each uses 16,384-event chunks, one stream, a 65,536-event optimizer window,
8,388,608 graph tokens, ordinary BCE and the joint normal-byte objective.
Training covers 8,526,701 known frames and validation 12,758,965 frames per epoch.

`protocol.json` records grouping, role assignments, budget and selection before
submission. Original reviewed file/session groups are retained. Validation has
already selected models and is reused as selection data. Calibration and
confirmation lists are explicitly empty/unavailable in the reviewed source-role
contract; reference captures are not repurposed. Capture labels do not prove
independent driving trips. There is no production promotion or frame-IID
uncertainty claim.

| Arm | CUDA gate | Fresh fit | Completeness report |
| --- | --- | --- | --- |
| Pooled | 8277819 | 8277820 | 8277821 |
| Vehicle | 8277822 | 8277823 | 8277824 |

All seven gate/fit/report jobs completed successfully. Each gate passed **196
tests**, including official CUDA output/cache/gradient parity and exact resume,
then the bounded source benchmark and public Ray/Lightning launcher smoke. The
pooled fit took **21m24s**, scoped **22m53s**; both used an NVIDIA A100 PCIe 40 GB.
These individual wall times are not a replicated throughput comparison.
Both fits completed 25 validation epochs with identical coverage and label
populations. Pair report **8277990** passed selected/final checkpoint sidecar
verification, actual epoch checks, prediction coverage/size checks and selected
prediction hashes.

## Paired result: a useful double cue, not an overall neural gain

| Fresh seed-42 arm | Best classification AP | Recording macro AP | Selected epoch | Final classification AP | Payload AP at selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | **0.947571** | **0.482980** | 24 | **0.940211** | **0.889674** |
| Vehicle | 0.925308 | 0.479462 | 24 | 0.890666 | 0.607918 |

| Validation recording | Pooled classification AP | Scoped classification AP |
| --- | ---: | ---: |
| Impala DoS-2 | 0.990355 | 0.948335 |
| Silverado DoS-4 | 0.975087 | 0.963612 |
| Impala force-neutral-2 | 0.553149 | 0.540896 |
| Impala rpm-2 | 0.313314 | 0.258489 |
| Impala standstill-1 | 0.712717 | 0.697156 |
| Silverado force-neutral-4 | 0.174780 | 0.007341 |
| Silverado double-4 | 0.044160 | **0.318883** |
| Silverado triple-4 | 0.577630 | 0.572702 |
| Silverado fuzzing-4 | 0.005633 | **0.007746** |

Every recording uses the same aggregate-AP-selected epoch within its arm, which
happens to be epoch 24 for both. No weak recording selects its own favorable
epoch. Whole-cohort classification support is identical: 12,758,965 frames,
36,484 positives, 12,722,481 negatives. Both payload heads cover the same
12,758,953 frames, including 36,472 positives; the twelve missing-payload fuzzing
positives do not disappear from classification counts.

At diagnostic threshold 0.5, pooled TP/FP/FN are **35,368 / 3,747 / 1,116**,
versus scoped **35,049 / 4,300 / 1,435**. Both produce zero FP on the two normal
captures at that threshold. These figures are not matched calibrated operating
points or independent false-alert estimates. Macro AP is the mean of nine
mixed-class recording APs; all-normal captures have undefined AP.

The isolated timing control therefore did not establish that substituting local
scales helps the neural model as a whole. Double improves while seven of nine
attack recordings decline. This does not rule out all local conditioning, prove
that a particular recurrent cell is missing, or justify adding another feature
combination without a separate hypothesis. The new pooled control also differs
from the older frozen winner; do not label that an independently confirmed
architecture improvement or a controlled seed-repeat estimate. Repeat the
retained mechanism on seeds 43/44 and finish source grouping/label audits before
another architecture intervention or promotion.

## Public checkpoint loading correction

After the fresh fits, a public-path audit found that the component builder fit
normalizers before Lightning restored checkpoint buffers. Although the saved
buffers subsequently overwrote the fresh tables, this violated the no-refit
contract and unnecessarily depended on source fitting during evaluation.

Built-in checkpoint resume/test now calls `prepare_from_datamodule` with fitting
disabled: it binds source/schema provenance, then Lightning restores the saved
tables and validates the vocabulary. Custom preparation hooks retain their
existing calling convention. Fresh runs still fit normally; the correction does
not change either frozen fresh-fit experiment.

A separate post-fit snapshot under `checkpoint-validation/` preserves the change.
CPU job **56961776** passed **15 tests**, including the actual public Lightning
test path for both scopes with both fitter functions replaced by errors, plus
exact optimizer/RNG resume. The final unmarked CPU suite passes 172 tests; the
196-case A100 gates preceded this loading-only correction. No GPU arithmetic or
fresh-fit math changed afterward.

Best epochs maximize aggregate classification AP with earliest-epoch tie breaking;
per-recording metrics use each arm's selected epoch. Final epoch metrics are also
reported. Threshold 0.5 remains diagnostic. One seed and reused selection data
cannot establish stable transfer or an independently confirmed improvement.

The evidence root retains `source-normalizer-audit.json`, the CPU log and
submission receipt, frozen source/config/dependency/cohort manifests for each arm,
and the automatic `pair-results.json` / `pair-results.md` destinations. Source
snapshots preserve all working changes and are not modified after submission.

## Reproduction

```bash
python -m scripts.event_quality_suite prepare POOLED --seed 42
python -m scripts.event_quality_suite prepare VEHICLE --seed 42 \
  --preset configs/experiments/graph_mamba_events_vehicle_scope_source.yml
python -m scripts.event_quality_suite verify POOLED
python -m scripts.event_quality_suite verify VEHICLE
python -m scripts.event_quality_suite submit POOLED
python -m scripts.event_quality_suite submit VEHICLE
python -m scripts.event_quality_suite status POOLED
python -m scripts.event_quality_suite status VEHICLE
```

Use distinct fresh directories for seeds 43/44 before promotion. These are fresh
fit workflows, not resume with a changed normalization namespace.
