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
the [causal-control evidence](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-11-02-causal-source-controls.md).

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
[training-stability note](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-11-06-training-stability-and-task-sharing.md).
Classifier-only training already improved late stability. EMA's benefit on this
core remains unmeasured; a new training run would be needed to measure it.
Best/final historical checkpoints cannot reconstruct an exact per-update EMA.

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
different vehicle. Numeric IDs are not assumed to have shared semantics [4].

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

The [December 16 archived source](snapshot-archive.md#source-workflow-retirement)
retains this workflow's command, profiles and report contracts. Its diagnostic
result does not install a novelty rule in the neural classifier. Current frozen
composite-system assessment uses the [detector pipeline](independent-detection.md).

## Optional EMA classifier

`configs/experiments/graph_mamba_events_classifier_ema.yml` extends the classifier
core and sets `ema_decay: 0.999`. Model configuration defaults to `None`, disabling
EMA. Enabled decay must be finite and strictly between zero and one and requires
classifier-only execution. The value 0.999 is an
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

## Sources

1. [FIDS: Filtering-Based Intrusion Detection System for In-Vehicle CAN, 2023](https://www.techscience.com/iasc/v37n3/54135/html).
2. [Morales-Brotons et al., Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits, 2024](https://arxiv.org/abs/2411.18704).
3. [Cha et al., SWAD: Domain Generalization by Seeking Flat Minima, NeurIPS 2021](https://arxiv.org/abs/2102.08604).
4. [Kidmose et al., can-sleuth: Sleuthing out the capabilities, limitations, and performance impacts of automotive intrusion detection datasets, 2025](https://link.springer.com/article/10.1007/s10207-025-01038-8).
