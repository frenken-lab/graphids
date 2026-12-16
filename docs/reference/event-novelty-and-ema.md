# ID novelty and parameter averaging

The classifier core has two independent, opt-in extensions: a saved-score study
of vehicle-specific ID novelty, and exponential moving average (EMA) parameters
for validation and test. Existing presets retain their behavior. Neither
extension is an independently demonstrated detector improvement.

## Research rationale and evidence

| Mechanism | Research basis | Adaptation here | Evidence limit |
| --- | --- | --- | --- |
| ID novelty | FIDS [1] supplements learned CAN detectors with rules, including IDs absent from normal training. | A fixed frame-level rule using vehicle-local verified-normal training ID sets. | Requires a vehicle profile; this is not zero-shot transfer to an unfamiliar vehicle. |
| EMA | Morales-Brotons et al. [2] study parameter averaging, prediction consistency and generalization. SWAD [3] studies averaging for domain generalization. | A parameter-only EMA alongside the live classifier, with independent causal scoring states. | The EMA study uses image classification and momentum SGD; our model uses AdamW and Mamba. This implementation is not SWAD and does not establish transfer gains. |

The project's November 2 diagnostic ID-novelty rule detected 163 of 172 fuzzing
frames and zero false-positive frames among 12,722,481 source-validation
negatives. These are reused source-selection observations with known vehicle
profiles, not independent confirmation or a certified false-alert rate. See
the [causal-control evidence](../empirical-notes/2026-11-02-causal-source-controls.md).
The new study compares this mechanism with the later saved classifier scores;
it does not assume the old detector comparison still describes the new weights.

The December 2 saved-score study (**CPU job 17499088**) aligned all 12,758,965
validation frames for each seed-42 comparator. At the 0.01% empirical normal-frame
FPR allowance (324 FP among 3,248,139 verified-normal selection frames):

| Historical comparator, own selected epoch | Fuzzing detections / 172, classifier | Classifier OR novelty | Additional FP across all validation negatives |
| --- | ---: | ---: | ---: |
| Classifier-only objective, full execution, epoch 74 | 12 | 164 | 0 |
| Joint objective, epoch 75 | 1 | 164 | 0 |

The novelty rule itself detects 163/172; the union can include known-ID positives
already detected by the classifier. The matched total budget remains at 324
normal-selection FP in both comparisons. These historical runs are not fresh
classifier-core replications. The result adds source-cohort evidence for a
vehicle-profiled rule; it neither confirms new-vehicle generalization nor changes
the neural classifier's AP. Evidence and input/output hashes are under
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-novelty-ema-20261202T184751Z/`,
in `classifier-novelty/` and `joint-novelty/`.

EMA is motivated by variation across training checkpoints, documented in the
[training-stability note](../empirical-notes/2026-11-06-training-stability-and-task-sharing.md).
Classifier-only training already improved late stability. EMA's benefit on this
core remains unmeasured; a new training run would be needed to measure it.
Best/final historical checkpoints cannot reconstruct an exact per-update EMA.

Final implementation verification passed **181 CPU tests** (job **17499207**) and
**208 A100 tests** (job **8848247**), including live-weight/RNG parity, skipped
updates, independent stream state, resume, dual checkpoint selection, score
retention and test-time device moves followed by training. Both EMA and plain-core
bounded/public launch checks passed. An independent saved-score recount verified
the novelty decisions, budgets and artifact hashes. These checks add no full-fit
or independent-generalization evidence.

## Historical fixed ID-novelty study

The archived `scripts.reports.novelty` command reads a completed candidate suite, its reviewed
source caches and its existing earliest aggregate-classifier-AP winner. The
prediction reader checks every physical row's recording, source identity,
timestamp, ID, label and support against those caches. Original classifier
metrics must reproduce before the report is published.

The normal profile for each vehicle is the union of IDs in its verified-normal
`train_query` recordings. Validation, attack-training, reference and target
roles never fit the profiles. Query frames do not update them. An unprofiled
vehicle abstains; unfamiliar source IDs are not automatically anomalous on a
different vehicle. Numeric IDs are not assumed to have shared semantics [7].

For a profiled vehicle, novelty is true exactly when the current ID is absent
from the frozen profile. Combined decisions use
`novelty OR classifier_probability >= threshold`. The two components remain
separate; the OR decision is not a calibrated probability or a new ranking score.

Thresholds are exploratory diagnostics on verified-normal source-validation
frames. For an empirical FPR budget `r` and `N` such frames:

1. Allow `floor(r * N)` false-positive frames in total.
2. Count the fixed novelty rule's normal false positives first. If they exceed
   the allowance, report the combined budget as infeasible.
3. Set a conservative classifier threshold on the remaining nonnovel normal
   frames using the remaining integer allowance. Equal scores are kept together;
   a tie can leave part of the allowance unused.

The report includes classifier-only decisions, novelty alone, the unadjusted OR
at the original classifier threshold, and the OR at the matched total budget.
Incremental TP/FP and overlap counts make the combination's effect explicit.
Reports cover the aggregate, non-DoS, normal exposure, families and recordings.
Unknown labels remain in physical coverage but not TP/FP denominators; novelty
abstentions remain in recall denominators. Counts are frames, not merged alerts.

Reproduce with the [December 16 archived source](snapshot-archive.md#source-workflow-retirement) inside a CPU Slurm allocation, using a new output directory:

```bash
python -m scripts.reports.novelty --suite EXISTING_SUITE --output NEW_DIRECTORY
```

The output includes frozen `profiles.json`, `report.json`, `report.md`, source
and dependency provenance, input hashes and artifact hashes. Historical suites
and predictions are read-only. No neural training, target scoring or production
calibration occurs. A positive diagnostic result does not automatically install
a novelty rule in the deployed classifier.

## Optional EMA classifier

`configs/experiments/graph_mamba_events_classifier_ema.yml` extends the classifier
core and sets `ema_decay: 0.999`. Model configuration defaults to `None`, disabling
EMA. Enabled decay must be finite and strictly between zero and one; the initial
implementation accepts classifier-only execution. The value 0.999 is an
engineering default, not an optimum established by [2].

Let `theta_t` denote live parameters after actual optimizer update `t`. Initialize
the shadow from the starting live parameters and update every actual step:

```text
shadow_0 = theta_0
shadow_t = decay * shadow_(t-1) + (1 - decay) * theta_t
```

There is no decay warmup or additional optimizer. Inactive windows advance
chronological coverage but update neither AdamW nor EMA. Shadow tensors are not
registered model parameters and never enter the optimizer. Fitted timing buffers
and stream states are not averaged. Initialization and updates consume no RNG.

Validation and public test score live and EMA parameters with independent
temporal/graph states and identical checkpoint-owned normalizers. A short,
exception-safe evaluation context restores the live parameters before training
or checkpoint callbacks run. Ordinary `stream` calls retain their live-weight
behavior. EMA evaluation uses no future events or query-fitted statistics.

| Variant | Metric prefixes | Prediction root | Checkpoint selector |
| --- | --- | --- | --- |
| Live | `val/`, `test/` | `artifacts/` | Earliest maximum `val/classification_frame_ap` |
| EMA | `val_ema/`, `test_ema/` | `artifacts/ema/` | Earliest maximum `val_ema/classification_frame_ap` |

Each root retains its own best/latest predictions and every epoch summary. The
six-column score format is unchanged. Prediction-storage guards account for both
variants. EMA increases evaluation work and state memory; no throughput gain is
claimed.

Both checkpoint selectors save live training parameters, optimizer/RNG state and
the shadow parameters, decay and actual update count. Selecting by EMA does not
turn the stored live parameters into averaged parameters. Either selected
checkpoint can resume its live training trajectory; public test restores and
scores both variants. Resume rejects a changed EMA setting, missing/corrupt shadow
state or an update count inconsistent with saved optimizer steps. Historical
checkpoints without EMA configuration retain the disabled default.

## Deferred research candidates

- **Per-ID recurrent payload history:** CANet [4] uses ID-specific recurrent
  subnetworks, while Temporal Graph Networks [5] combine memory with graph
  operators. A shared-cell adaptation could maintain separate state per ID
  without a fixed learned ID vocabulary. The current graph stores global encoder
  states; no local recurrent encoder is added here. Prior transition controls
  did not repair every weak capture, and first-occurrence fuzzing has no history.
  CANet's decoded signals and ID-specific weights differ from this proposed
  shared-cell raw-frame adaptation.
- **Focal loss:** [6] dynamically downweights easy examples, unlike a fixed
  positive-class weight. It can emphasize difficult negatives as well as rare
  attacks; the earlier weak balance results do not justify an automatic switch.
  This change retains ordinary BCE.
- **More normal coverage:** the score-tail audit found legitimate validation
  byte values absent from training. Additional reviewed operating modes require
  a separate provenance/split decision. Arbitrary payload jitter, time warping or
  ID permutation is not assumed to preserve attack labels. No population is
  expanded or target record relabeled in this implementation.

## Sources

1. [FIDS: Filtering-Based Intrusion Detection System for In-Vehicle CAN, 2023](https://www.techscience.com/iasc/v37n3/54135/html).
2. [Morales-Brotons et al., Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits, 2024](https://arxiv.org/abs/2411.18704).
3. [Cha et al., SWAD: Domain Generalization by Seeking Flat Minima, NeurIPS 2021](https://arxiv.org/abs/2102.08604).
4. [Hanselmann et al., CANet: An Unsupervised Intrusion Detection System for High Dimensional CAN Bus Data, 2019](https://arxiv.org/abs/1906.02492).
5. [Rossi et al., Temporal Graph Networks for Deep Learning on Dynamic Graphs, 2020](https://arxiv.org/abs/2006.10637).
6. [Lin et al., Focal Loss for Dense Object Detection, ICCV 2017](https://arxiv.org/abs/1708.02002).
7. [Kidmose et al., can-sleuth: Sleuthing out the capabilities, limitations, and performance impacts of automotive intrusion detection datasets, 2025](https://link.springer.com/article/10.1007/s10207-025-01038-8).
