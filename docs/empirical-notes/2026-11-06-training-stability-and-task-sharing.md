# Training stability and task sharing after the scheduling experiment

The completed scheduling comparison supports testing optimization stability and
encoder sharing before increasing model size. Interleaving improves some selected
checkpoint metrics but leaves weak-family regressions and late-training collapse.
The next experiments retain message resolution, causal per-ID context and the
graph branch while changing one training variable at a time.

## Completed scheduling results

Ascend training jobs **8348442** (recording) and **8348443** (interleaved) each
completed 100 epochs and 13,200 optimizer updates. Final comparison **8348444**
completed with exit code zero on November 6 at 06:40:33 EST. Evidence root:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-schedule-direct-20261105T183632Z/
```

`comparison-results.json` retains verified metrics, checkpoint hashes and learning
curves; each run's `.graphids/objective-gradients.jsonl` retains window diagnostics.
The comparison verifies identical initial model and fitted-buffer states. Both
arms use seed 42, 8,526,701 training frames and 12,758,965 validation frames per
epoch, 526 chronological chunks and 132 updates per epoch. Per-chunk loss weights
match, including the original recording-window denominators under interleaving.

| Measurement | Recording | Interleaved |
| --- | ---: | ---: |
| Classifier-selected epoch, one based | 49 | 37 |
| Selected classifier AP | 0.980453 | 0.975507 |
| Selected non-DoS classifier AP | 0.613016 | 0.739008 |
| Selected family macro classifier AP | 0.511287 | 0.506326 |
| Selected recording macro classifier AP | 0.522919 | 0.525300 |
| Payload AP at classifier-selected epoch | 0.694936 | 0.838438 |
| Highest payload AP across all epochs | 0.854781 at epoch 24 | 0.838438 at epoch 37 |
| Final classifier AP | 0.068690 | 0.276460 |
| Final payload AP | 0.015708 | 0.185986 |
| Last 20 epochs mean classifier AP | 0.600568 | 0.345612 |
| Last 20 epochs classifier AP range | 0.068690 to 0.973526 | 0.256122 to 0.838887 |
| Negative cosine among sampled joint windows | 237/500, 47.4% | 758/1600, 47.375% |
| Updates requiring global norm clipping | 38.568% | 83.992% |
| Median clipping scale across all updates | 1.000000 | 0.292940 |

AP is average precision. Non-DoS excludes entire reviewed DoS captures and retains
normal captures. Family macro AP excludes single-class groups. These are reused
source-selection results from one matched seed. Neither schedule is promoted.
Different sampled joint-window populations make the conflict rates descriptive;
they do not establish equal interference or causation.

| Family classifier AP at classifier-selected epoch | Recording | Interleaved |
| --- | ---: | ---: |
| DoS | 0.999962 | 0.999975 |
| Double spoofing | 0.069187 | 0.000545 |
| Gear spoofing | 0.791784 | 0.876499 |
| Random ID fuzzing | 0.000686 | 0.006362 |
| RPM spoofing | 0.249463 | 0.041576 |
| Standstill | 0.890053 | 0.999975 |
| Triple spoofing | 0.577878 | 0.619348 |

Interleaving removes the 84-update classifier-only tail and distributes normal
payload exposure over 125 rather than 47 updates. It also changes gradient
composition, clipping and Adam history. Matched cumulative objective weights do
not imply matched parameter updates. Its better payload AP at the classifier
winner reflects better checkpoint alignment; the recording arm reaches a higher
payload peak at another epoch.

## Training experiments

First compare constant learning rate **1e-4** under both schedules against the
completed **1e-3** controls. Keep initialization, exposure, denominator policy,
chunk boundaries, architecture, clipping threshold 1 and 100-epoch budget fixed.
Do not add learning-rate decay or change objective weights in this comparison.
Historical controls retain their frozen source; validate default-joint behavior
before interpreting new runs as a continuation of the same experiment.

Use the existing shared-source scheduling workflow with these presets:

- `configs/experiments/graph_mamba_events_schedule_recording_lr1e4.yml`
- `configs/experiments/graph_mamba_events_schedule_interleaved_lr1e4.yml`

Inside a CPU Slurm allocation, prepare a new output directory:

```bash
.venv/bin/python -m scripts.event_schedule_pair prepare NEW_STUDY_ROOT \
  --recording-preset configs/experiments/graph_mamba_events_schedule_recording_lr1e4.yml \
  --interleaved-preset configs/experiments/graph_mamba_events_schedule_interleaved_lr1e4.yml
```

`submit NEW_STUDY_ROOT` queues the shared CUDA gate, both dependent fits and the
comparison after both fits terminate. Keep classifier and payload winners
separately. Compare family/non-DoS/recording AP at the declared selected epoch,
payload peaks, all-epoch curves, last-20-epoch performance, adjacent-epoch changes
and clipping. The report now includes payload peak and clipping summaries.
Test decay only as a subsequent intervention on the more promising recipe.

The implementation carries detached states across parameter updates. From chunk
identities in the logs, a recording's cached state is reused after a median of
one optimizer update in the recording arm versus two in interleaving; maximum
intervals are one and 24. This is a state-staleness hypothesis, not a diagnosed
fault. A later controlled probe should compare cached continuation against
states rebuilt from causal prefixes under fixed current weights. Any training
refresh must replay prefixes without duplicating scored targets and must report
the added compute and approximation from bounded prefixes.

## Architecture and objective controls

After screening learning rate and scheduling, compare the joint model with
independent classifier and payload models using the chosen recipe. The model
already has separate readout heads; this experiment asks whether their temporal
encoders should share parameters.

The first implementation adds `classification_weight`, default 1, alongside the
existing `payload_weight`, default 1. Both must be finite and nonnegative and at
least one must be positive. A zero weight omits that branch from backward so its
private parameters receive no AdamW updates. Windows with no targets for either
active objective advance recording coverage and state but skip the optimizer,
including momentum and weight decay. Gradient logs distinguish optimizer updates
from traversed windows. Existing checkpoints default the missing classification
weight to 1 when restoring their model configuration.

Candidate independent-task presets are:

- `graph_mamba_events_classification_only.yml`: weights 1/0, selects classifier AP.
- `graph_mamba_events_payload_only.yml`: weights 0/1, selects payload AP.

Both initially extend the recording 1e-4 recipe; update that choice explicitly
after the scheduling screen. These presets are not promoted recipes. Prepare them
individually with `scripts.event_quality_suite --preset`; the matched scheduling
pair reporter is intended for joint models. Both retain the complete source
cohort and validation coverage. Payload gradients use verified-normal training
captures with verified lengths only. Attack-only windows cause no optimizer
updates in the payload control, so its optimizer budget differs from the joint
run even with equal epochs and traversed frames. Compare normal target exposure,
effective updates and compute explicitly. Validation attack labels still select
the payload epoch, so the experiment has normal-only training loss with supervised
source model selection, not a fully unsupervised evaluation protocol.

Reports mark disabled heads as untrained and choose the trained head's metric;
untrained scores must not be treated as detector results. The classifier repeat
diagnostic rejects payload-only runs. An independent payload detector needs its
own family/support/budget analysis before it can inform a combined detector.

If independent training improves the relevant objectives, next test a shared
input projection or first temporal block with private later blocks and recurrent
states. Profile conflicts per layer before deciding where to split. A wider
backbone, replacement sequence model, family-specific heads and new graph
mechanisms remain later hypotheses.

## Other variables and detector selection

Test payload weight 1 versus 0.1 only after the single-task controls. Large
payload/classifier gradient ratios can reflect nearly solved classifier windows;
they do not alone determine an appropriate weight. Log per-layer task gradients
and actual parameter-update magnitudes. GradNorm is a candidate for persistent
magnitude imbalance; PCGrad is a candidate for harmful directional interference.
Neither replaces evidence that both tasks benefit from sharing.

At each head's separately derived 0.01% empirical normal-frame FPR threshold,
the recording arm's selected payload scores add 111 RPM positives and 171 double
positives beyond classification, with 66 and 797 additional negative frames in
those respective captures. The interleaved arm adds 73 RPM positives with five
additional negatives, but no extra double positives and 352 additional negatives.
These source-selection diagnostics motivate studying complementary decisions.
Calibrate a combined rule against one total false-alert budget on independent
normal captures; OR-ing two independently budgeted heads changes that budget.
Retain unsupported payload positives as misses in recall denominators.

Audit normal score distributions by CAN ID, byte position and vehicle before
testing conditional score normalization or likelihood ratios. Preserve explicit
support/backoff for sparse or unseen IDs. Check train/validation payload changes,
positive exposure and label ambiguity in weak families before adding positive
weights. Numeric CAN IDs do not guarantee shared semantics across vehicles.

DoS contributes 31,878 of 36,484 validation positives, about 87.4%. Aggregate AP
therefore gives DoS substantial influence. Future model selection should declare
a family-sensitive rule before fitting, such as family macro AP with a specified
aggregate-performance floor. Keep the historical aggregate-AP rule for the current
learning-rate comparison; changing that rule is a separate intervention.

Screen interventions with seed 42, then compare the strongest candidate and its
control over at least three matched seeds. Separate variability across training
seeds from variability across independent captures. Freeze the recipe, selection
rule and calibration before opening reserved targets. Additional independent
weak-family captures and longer independent normal exposure are priorities.
Incident recall and delay require trusted interval/state labels.

## Research supporting the experiment sequence

- [Recon, ICLR 2023](https://arxiv.org/abs/2302.11289) studies making high-conflict
  shared layers task-specific. This motivates testing partial sharing; its
  benchmarks do not establish the correct CAN architecture.
- [GradNorm, ICML 2018](https://arxiv.org/abs/1711.02257) adapts task weights using
  gradient magnitudes. [PCGrad, NeurIPS 2020](https://arxiv.org/abs/2001.06782)
  projects conflicting task gradients. They address different optimization issues.
- [Nalisnick et al., ICLR 2019](https://arxiv.org/abs/1810.09136) show failures of
  generative likelihood for out-of-distribution detection. The result supports
  validating anomaly score interpretation rather than assuming likelihood alone
  will identify every attack.
- [Koltai et al., 2026](https://arxiv.org/abs/2606.30430) benchmark CAN IDS methods
  across datasets and find substantial variation, supporting independent
  generalization evaluation.

## Implementation status

The first implementation provides the lower-learning-rate scheduling presets,
independent objective weights and presets, trained-head-aware suite reports,
inactive-window optimizer handling and expanded stability reporting. Encoder
splits, state refresh, adaptive weighting, gradient surgery, fusion and changed
selection rules remain subsequent experiments.

Cardinal validation **16228514** completed with exit code zero in 1m30s:
154 CPU tests passed, documentation lint passed and the strict documentation
build passed. Ascend validation **8367756** passed all **171 tests**, including
official-CUDA inactive-window and resume checks, and completed batched versus
serial output/cache/gradient checks plus public-launch smoke fits for all four
new presets. All four bounded checks began from the same tensor/buffer hash.
Ruff passes and all changed Python files satisfy formatting and diff checks.

Validation evidence and the frozen source are retained under:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-training-controls-20261106T150343Z/
```

`implementation.json` records validation jobs and the capacity check;
`cuda-gate/gate.json` is passed. At this initial implementation check, no full learning fit was submitted: the
original two-arm storage guard required about 139 GiB, versus 114 GiB available.
The retention change below supersedes that capacity requirement for new presets.


## Prediction storage efficiency

The original capacity requirement was persistent disk storage. A complete epoch
stores 12,758,965 rows with six float64 values each, or 612,430,320 bytes. Two
100-epoch histories require 122,486,064,000 bytes (114.07 GiB), and the 20 percent
headroom plus 2 GiB allowance raises the guard to 138.89 GiB. GPU memory is a
separate resource; reducing artifact retention does not reduce GPU RAM.

New 1e-4 presets opt into `graphids.callbacks.RetainSelectedEventScores`.
They preserve the complete aggregate and recording metric summaries for every
epoch, plus exact full prediction files for the classifier winner, payload winner
and latest epoch. Earliest ties match checkpoint selection. Disabled heads do
not retain an extra winner. Old runs and the original presets keep their original
retention policy.

Before cleanup, a joint run can temporarily have four full epochs: two winners,
previous latest and newly completed current. The two-arm peak prediction budget
is therefore 4,899,442,560 bytes (4.56 GiB); including the existing guard gives
**7.48 GiB**, about 8.03 decimal GB. After cleanup, the pair retains at most six
full epoch files, 3.42 GiB, plus compact indices, logs and checkpoints. This is a
96 percent reduction in prediction storage at peak, without changing numeric
precision, the cohort or training updates.

Every retired file is explicitly marked `storage.retained: false` with
`retention: selected_and_latest` in its retained `index.json`. Cleanup validates
winner/latest files and unchanged validation coverage before removing any binary.
Readers give an explicit intentional-retirement error instead of treating it as
corruption. Completeness reports retain every epoch in the curve; repeat reporting
permits retirement only when the callback is configured and still requires the
selected and final raw predictions. Arbitrary retrospective frame-level analyses
of other epochs require a run configured to retain all predictions.

This change applies to newly generated artifacts. Historical 100-epoch evidence
has not been pruned. The new capacity estimate removes the storage blocker for
the next lower-learning-rate comparison.

Retention validation **Cardinal 16228630** passed **158 CPU tests**. The shared
CUDA gate **Ascend 8368009** passed **176 tests**, followed by five-epoch toy fits
**8368010/8368011** and complete comparison **8368012**. Both arms retain all five
epoch summaries and exactly two prediction files (the tied classifier/payload
winner and final epoch); selected metrics reproduce exactly. Initial states
match. Documentation lint, strict build and Ruff pass. Evidence:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-score-retention-20261106T151541Z/
```

`integration/` retains the completed validation; `implementation.json` records
receipts and storage budgets. CPU preparation **16228635** then froze the full
100-epoch, seed-42, constant-1e-4 pair under `full-study/`. Submission is complete:
shared CUDA gate **8368161**, recording fit **8368162**, interleaved fit
**8368163**, and comparison **8368164**. The fits require their own gate to pass;
the final report runs after both terminate. These are submitted experiments, not
new model-quality results.
