> Historical model reference preserved on 2026-12-04 for experiment commands, measurements and receipts. Current architecture is in the [model guide](../reference/graph-mamba-events.md).

# Message-preserving graph–Mamba input

The active model path uses `can_event_dm` with `event_graph_mamba`. Every observed
CAN frame enters the temporal encoder in physical recording order. This follows
the requirement to preserve raw observations and let the model learn its own
representations. The snapshot implementation is retired to the verified [source archive](../reference/snapshot-archive.md).

The historical source preset is `configs/experiments/graph_mamba_events_source.yml`.
It selects the per-ID timing-gap model from the October 30 matched ablations:
source-validation classification AP 0.9257 at epoch 25, compared with 0.0478
for the one-stream baseline. This is one seed and a source-validation comparison;
weak attack-family coverage and independent operating-point evaluation remain open.
Snapshot weights and calibration use a separate architecture and cannot load here.

## Experiment status — December 2, 2026

The November 23 weight screen and graph controls are complete. Weight 0.1 failed
all three relative selection criteria; weight 1 remains the joint reference.
Joint graph context improved selected non-DoS/family AP across seeds 42/43/44,
while no-graph training had better late stability. These are descriptive reused-
source results, not independent generalization. The completed reports are
`event-payload-weight01-20261123T171416Z/weight-results.json` and
`event-publication-controls-20261123T171416Z/component-results.json` under the
experiment-runs root. Earlier queued/pending descriptions are superseded.

The active classifier core retains raw payload inputs, pooled per-ID timing,
the temporal encoder and causal graph.
Do not submit new full fits. The new preset is
`configs/experiments/graph_mamba_events_classifier_core.yml`; the historical source
preset remains available for reproduction and is not silently changed.

The classifier implementation and five-suite preparation completed December 1.
December 2 readout consolidation passed 172 CPU and 197 A100 tests, before/after
seeded parity and bounded/public checks for core and joint execution. The five
frozen suites remain unchanged and unsubmitted. These are implementation checks;
component-training results and independent assessment remain pending. Receipts
are in the [publication record](2026-11-23-ctat-publication-controls.md).

## Classifier-core execution

Optional saved-score ID-novelty evaluation and parameter averaging are described
in [ID novelty and EMA research](../reference/event-novelty-and-ema.md), including primary
citations, configuration, checkpoint behavior and evidence limits. Existing
presets keep EMA disabled; the novelty rule remains a separate diagnostic.

`execution_mode` is `full` by default, preserving historical behavior and
checkpoint loading. Explicit `classifier_only` requires objective weights 1/0.
It allocates no payload head and performs no payload forecast, byte loss, task-
conflict gradient measurement or payload checkpointing. It does not carry the
forecast-only previous-bus state or gather previous-ID forecast features. Graph
nodes, temporal caches, raw payload inputs and train-fitted timing remain.

Core outputs contain only `classification_logits`. Score indices explicitly
list `heads: [classification]`. The six-column FP64 binary layout is preserved;
unavailable payload NLL is NaN and payload support is false. Payload metrics and
cross-head comparisons are omitted, not interpreted as detector failures. Legacy
indices without `heads` retain their original two-head interpretation. Score
retention keeps classifier winner/latest predictions and every epoch summary.

The readout keeps the classifier sequence explicit: temporal states → causal
graph aggregate → gated residual and normalization → classifier. Private helpers
contain tiled graph aggregation and historical payload forecasting. Classifier
execution does not transfer forecast-only routing indices; graph-disabled
execution skips the combined projection bank. Per-stream history and routing
capacity checks remain active in both settings. This organization preserves the
model/configuration interfaces and checkpoint parameter names.

Checkpoint configuration binds execution mode. Cross-mode resume is rejected;
old full-mode weight-zero checkpoints are not silently converted. Bounded tests
compare common initial tensors, classifier logits, gradients, optimizer updates
and graph/temporal state with explicit RNG. Removing payload-head construction
changes RNG draws, so identical full-training trajectories are not claimed.
Parameter counts, peak memory and timings are reported by the bounded gate.

`python -m scripts.event_core_study prepare NEW_ROOT` inside a CPU Slurm allocation
freezes five missing comparisons: classifier-core graph-on seeds 43/44 and graph-
off seeds 42/43/44, using recording/1e-4, 100 epochs and the historical earliest
aggregate-AP winner rule. Each suite has its own frozen source and CUDA gate.
`verify NEW_ROOT` checks hashes and prepared-only status; there is no study submit
command. Existing classifier-only seed 42 is a historical anchor, not a fresh core
replication. Component attribution must disclose implementation differences;
fresh matched implementations are required before stronger training-causality
claims. No target loading, calibration or full training occurs in this phase.

## Independent training objectives

The model accepts finite nonnegative `classification_weight` and `payload_weight`,
both defaulting to 1; at least one must be positive. Zero weights omit that loss
branch from backward, leaving its private parameters without gradients or AdamW
weight decay. Windows with no active targets advance chronological coverage and
state but skip the optimizer. Observational logs record `optimizer_update` and
the actual cumulative `optimizer_step`; traversed windows can outnumber updates.
Historical checkpoints without `classification_weight` restore with value 1.

The `graph_mamba_events_classification_only.yml` and
`graph_mamba_events_payload_only.yml` presets are experimental controls using
the recording schedule and constant 1e-4 learning rate for 100 epochs.
This recording/1e-4 recipe was selected after the completed scheduling screen.
They retain the full source cohort; payload training uses verified-normal captures
only. Payload-only attack windows do not update parameters, so effective update
budgets differ. The payload preset selects by `val/payload_frame_ap`, using source
validation labels for model selection. Standalone suite reports expose
`selection_metric`, `classification_trained` and `payload_trained`; recording macro
AP and weakest-recording ordering use that selected head. Scores from a disabled
head remain diagnostic outputs and must be excluded from detector comparisons.
Classifier repeat diagnostics reject payload-only runs.

The matched 1e-4 scheduling presets extend the original recording/interleaved
presets without changing exposure or per-chunk denominators. The shared scheduling
workflow accepts them through `--recording-preset` and `--interleaved-preset`.
Encoder separation and state refresh remain later experiments. The fixed novelty
OR rule is evaluated separately using saved scores; independent confirmation and
calibration remain open. Prepared component controls are optional and deferred.

## Graph-context component control

`use_graph_context` defaults to true. The experimental false setting replaces
classifier graph attention/gating with the same pointwise layer normalization
of the temporal hidden state. It retains the temporal encoder, per-ID state,
normal-payload predictor, source normalizers and causal state boundaries. Query,
key, value and graph-gate parameters remain allocated to preserve initialization
order but receive no gradients or AdamW updates when disabled. Active parameter
counts must therefore distinguish allocated and trained parameters.

`graph_mamba_events_no_graph_context.yml` extends recording/1e-4 for 100 epochs.
Its completed weight-1 seeds 42/43/44 are recorded in component report 8756827;
all fits and reports completed November 23. Legacy checkpoints without the switch
default to true; loading with a different setting is rejected. Bounded validation
passed 150 CPU and 182 CUDA tests (jobs 17102655/8751688). The completed comparison
supports classifier graph context under the joint objective; graph contribution
under BCE alone remains an explicit missing control. See the
[publication-control record](2026-11-23-ctat-publication-controls.md).

## Prediction storage retention

New 1e-4 presets enable `graphids.callbacks.RetainSelectedEventScores`. Every epoch
keeps its full `index.json`, aggregate/recording metrics, physical coverage and
chunk provenance. Full float64 predictions remain for each active head's earliest
best-AP epoch and the latest epoch. Raw files from other completed epochs are
retired after the new epoch publishes its exact metrics. Their indices explicitly
record `storage.retained: false`; readers distinguish intentional retirement from
missing/corrupt predictions. Selected/final diagnostics still require raw scores.

For 12,758,965 validation frames, the pair's peak raw prediction storage falls
from 114.07 GiB to 4.56 GiB. The preparation guard includes prior latest and the
newly written epoch, 20 percent headroom and 2 GiB extra: **7.48 GiB** in total.
Metric scratch space remains local to the compute allocation. Old presets retain
all epoch predictions unless the callback is explicitly added. Disable the
callback with `score_retention: null` to keep arbitrary epoch frame diagnostics;
preparation then applies the full-history storage estimate. Existing artifacts
are not rewritten by enabling retention on a new experiment.

## Selected per-ID timing gap

The model and `can_event` representation default to schema 2.
Each frame retains raw elapsed time and bus interarrival time, plus three header
features: normalized preceding same-ID gap, normalizer support, and first-seen
indicator. The encoder has 51 input fields and the forecast header has 35.
Representation 2 prepares same-ID predecessor indices across chunks without
changing the lossless on-disk caches. The index costs eight bytes per event;
sorting needs additional temporary CPU memory during setup. Preceding payload
copies and graph-entry timestamps are no longer carried.

Normalizers fit only verified-normal `train_query` captures, using at most 65,536
deterministic evenly spaced pairs per capture. They apply `log1p(gap / scale)`
with median positive-gap scale, robust median/IQR centering, and a frozen 99.9th
percentile clip at least as large as the scale. Near-zero IQR uses unit spread.
Supported numeric IDs have their own tables; other IDs use the pooled same-ID-gap
table and a false support indicator. `timing_min_support` defaults to 32 sampled
pairs. Fitted tables are checkpoint buffers, validated on load and never refitted
from evaluation traffic. The legacy unused bus-normalizer row remains in the
buffer to preserve selected-checkpoint identity.

The separate opt-in preset
`configs/experiments/graph_mamba_events_vehicle_scope_source.yml` uses model
schema 3 and `timing_scope: vehicle`, with the same representation schema 2,
51 observation fields and 35-field header. It fits separate normalizer tables
only from each vehicle's verified-normal training queries. A known vehicle's
unsupported IDs use that vehicle's pooled same-ID-gap distribution with false
ID support. Vehicles without an approved fitted profile use the original
source-pooled lookup, including its per-ID support and fallback rules. Explicit,
nonempty `batch.vehicle` metadata is required; it selects statistics and is never
concatenated to learned observations or embedded. Stream state binds the vehicle
so a continuation cannot silently switch normalizers.

The schema-3 checkpoint stores a canonical UTF-8 vehicle vocabulary, namespaced
29-bit ID keys, per-ID tables and per-vehicle fallback tables as persistent
buffers. The input contract binds the vocabulary digest and normalization scope;
loading validates shapes, ordering, keys and finite positive scales. Evaluation
and resume load these buffers without refitting. Schema 1/2 checkpoints retain
their original pooled path; cross-schema resume is rejected. Scoped fits start
fresh, and neither a loaded pooled checkpoint nor query observations implicitly
create an approved vehicle profile. The selected default remains schema 2.

The historical source preset uses one stream, unweighted BCE, a joint payload objective,
25 epochs, 16,384-event chunks and a 65,536-event optimizer window.
`python -m scripts.event_quality_suite prepare OUTPUT --seed 42` freezes one
candidate. `submit OUTPUT` creates three jobs: a CUDA gate, the fit after a
successful gate, and a report after the fit terminates. `status OUTPUT` refreshes
accounting and `candidate-results.json`. Separate directories and `--seed` select
repeat runs. Preparation alone does not submit anything.

For a fresh 100-epoch fit, prepare with
`--preset configs/experiments/graph_mamba_events_source_100epochs.yml`.
This extends the selected recipe with a 100-epoch minimum/maximum and a three-hour
Slurm limit. Preparation preserves the preset's epoch budget and scales the
complete-prediction storage check to it (about 61.2 GB for 100 epochs on the
reviewed source cohort).

Each epoch summary includes `recording_macro_ap` over mixed-class recordings and
`recordings_by_ap` ordered weakest first. Undefined single-class AP is excluded
from that mean; all recording metrics remain available. The CLI shows the three
weakest recordings at the aggregate-AP-selected epoch. Checkpoint selection still
uses aggregate AP.

The weakest-recording lines compare classification and payload AP at that same
epoch, including supported payload rows versus known classification rows. These
APs may cover different populations. Classification-only runs show `untrained`
instead of presenting their payload scores as a detector result.

For the separate classifier diagnostic, run `python -m scripts.event_classifier_pilot
--config WINNER.yml --checkpoint WINNER.ckpt --output NEW_DIRECTORY` inside one
A100 allocation. It freezes the checkpoint and timing buffers, disables dropout,
and trains two identically initialized linear heads for five epochs: ordinary
BCE and training-recording-balanced attack positives capped at 10. Negatives and
total positive weight retain their original exposure. Both arms share each
causal forward pass and the original loader/windows. The final heads and original
classifier are evaluated on the same complete validation cohort. `pilot.json`
contains metrics, weights and coverage; `classifier-heads.pt` contains only the
adapted heads and base checkpoint identity. This is a diagnostic adaptation stage,
not full-model resume or a change to the selected preset. The repository's
`MODEL_IMPROVEMENT_PLAN.md` records the pilot protocol and measured results.

`python -m scripts.event_failure_report --pilot PILOT_ROOT --focus FOCUS.json
--output NEW_DIRECTORY` diagnoses saved pilot predictions in a CPU allocation.
The focus file maps explicit validation recording keys to lists of matched
training keys, including empty lists for unmatched captures. The report verifies
all source-validation rows, fits vehicle-scoped byte/transition support only on
verified-normal training queries, reconstructs checkpoint-owned timing support,
and compares heads at empirical normal-validation frame budgets. Unsupported
payload rows remain in recall denominators. `report.json` and `report.md` record
exposure, support, score distributions, disagreement, matched-budget decisions
and physical-row examples. These are source-selection diagnostics; they do not
refit the encoder, open target files or provide calibrated alerts/hour.

`python -m scripts.event_causal_controls --pilot PILOT_ROOT --output NEW_DIRECTORY`
compares two simple controls with the original classifier and payload scores on
every source-validation capture, inside a CPU allocation. ID novelty flags IDs
absent from that vehicle's verified-normal training union. The timing control
uses the absolute normalized same-ID gap, with separate frozen training tables
per vehicle and the existing log/median/IQR/clip rule. It requires 32 sampled
training pairs per ID; first occurrences and unsupported IDs abstain. Neither
control assumes matching numeric IDs have shared semantics across vehicles.
Unprofiled vehicles abstain. These controls are source diagnostics, separate from
the model's checkpoint-owned, pooled normalizer.

The report includes the fixed ID-novelty alarm, empirical normal-frame budgets,
known-ID/startup/common-gap-support strata, supported AP denominators and
recording macro AP. Unsupported positives remain in budgeted-recall denominators.
All saved classifier arms are checked for row alignment and unchanged payload
scores; original classifier/payload metrics must reproduce exactly. `report.json`
retains frozen profiles and provenance, and `controls-*.npz` preserves every
control score and support/first-seen mask in physical-row order. Selection-data
thresholds and vehicle-specific support do not establish calibrated alert rates
or held-out-vehicle improvements.

Append `--payload-transition` to that command to include paired categorical
byte-frequency and same-ID byte-transition controls. They count all bytes and
preceding byte pairs from verified-normal training queries with verified lengths,
separately for each vehicle, ID and byte position. The marginal distribution has
one uniform prior observation across 256 byte values; the conditional distribution
has 32 prior observations distributed according to that marginal. Sparse
transition contexts blend toward the marginal; missing preceding bytes, first
occurrences and unseen contexts use it directly. These constants are fixed before
evaluation. Query traffic never updates counts.

Both controls score mean negative log likelihood across current valid bytes and
share exactly the same support: every valid current byte position must have a
normal-training profile. Missing/unverified payloads, untrained positions and
unprofiled vehicles abstain for the whole frame. The `byte_supported` stratum
compares both controls and neural heads on identical rows. `byte_backoff` and
`byte_fully_conditioned` partition supported frames according to whether all
current byte positions have observed training transition contexts. Even these
observed contexts retain marginal smoothing. Per-frame byte counts, scores and
masks are saved with the control predictions; `payload-profile-*.npz` preserves
the sparse integer training tables, with hashes and fit exposure in the report.

`python -m scripts.event_score_diagnostics --controls PAYLOAD_CONTROL_ROOT
--output NEW_DIRECTORY` diagnoses those frozen artifacts inside a CPU allocation.
It verifies report/profile/score hashes, reproduces the native local-gap scores,
and requires the source-training pooled fit to match every scored per-ID table
in the selected checkpoint exactly. Unscored bus/fallback rows allow at most eight
float64 ULP of rounding, recorded separately; predictions retain the checkpoint
buffers. Four diagnostic controls vary table scope (vehicle-local or
pooled) and inference-time clipping on the identical intersection of supported
preceding-ID rows. Fitted scales, log medians and IQRs remain fixed, including
their original training clip; the unclipped controls remove only the evaluation
transform's upper clamp. The classifier is compared on the same rows. Unknown
labels remain excluded from metrics; unsupported attack frames remain misses in
budgeted recall. These thresholds are fitted for diagnostics only.

For each payload budget, the report attributes the entire excluded boundary tie
to recording/vehicle/ID groups and shows the normal FP count that including that
tie would cause. Byte-level examples reproduce the score from frozen marginal
and pair counts. Per-ID training versus normal-validation score quantiles help
identify scale differences and training-coverage gaps; the training quantiles
are in-sample and cannot calibrate future errors. `report.json` preserves all
attributions, common/native support, signed positive-gap summaries and provenance.
`timing-*.npz` retains full timing scores and masks in physical row order. No
diagnostic arm changes checkpoint selection or the production input contract.

The no-elapsed, normalized-bus, payload delta/XOR and graph-age paths and the
weighting/interleaving/classification-only generators have been retired. Their
completed artifacts and frozen source remain in the October 30 suite. The
selected schema-2 checkpoint and schema-1 baseline checkpoints remain loadable;
neutral historical feature flags are accepted and removed during configuration
validation. Active flags for removed variants fail explicitly and require the
original frozen source. Schema 1 requires `use_id_gap: false`.

## Input contract

One event contains the numeric CAN arbitration ID, observed payload bytes,
payload length, and timestamp. The cache preserves all 29 ID bits, exact byte
values, FP64 physical timestamps, equal-timestamp row ordering, and every physical
CSV row, including duplicates and messages subsequently overwritten within the
same 10 ms interval. Source rows already subject to reviewed clock repair retain
their reviewed ordering; this path does not independently repair or sort clocks.
It does not reconstruct unavailable wire fields such as an absent IDE/RTR flag.

The neural input directly encodes the available frame fields:
eight byte values scaled by 255, eight byte-presence masks, 29 ID bits, length
scaled by eight, elapsed recording time, the preceding bus interarrival time,
and the three per-ID timing features described above.
Elapsed time and interarrival are computed in FP64 and converted to the model's
usual floating point dtype at projection. Absolute clock origin is retained in
the cache but is not a learned recording-identity feature. There are no binned
counts, payload-change summaries, byte-difference heuristics, or
correlation-selected graph edges. Normal timing statistics supply only the
explicit per-ID gap normalization. Labels, normality flags,
recording names, roles, vehicles, and source interfaces do not enter the encoder.
Normality and payload provenance only control eligible training targets.

Chunks are execution units, not summaries. Every constituent event is encoded
and scored individually. During training, each frame is a scored target exactly
once per epoch. Both Mamba caches, latest per-ID memory, and previous-bus state
carry across chronological chunks and detach at each chunk boundary for truncated
backpropagation. History resets at recording boundaries. Training and inference
use the same functional scan; inference wraps it in `no_grad`. Unknown labels
remain unknown and are excluded from supervised loss.

`stream_batch_size` selects 1 to 16 independent recordings on one GPU, limited
by the distinct reviewed training recordings available. The
scheduler batches equal-length chunks and groups short tails by their exact
length, replacing completed recordings with fresh streams. It never inserts
fake events, replays warmup rows or drops tails. `chunk_events * stream_batch_size`
must fit both `max_microbatch_events` (default 65536) and
`effective_batch_events` (default 65536). Raise the explicit microbatch cap
when testing more streams at a fixed chunk length; it can be configured up to
262144 events for at most 16 streams. Each optimizer
window declares its complete eligible classification and normal-payload target
counts on the CPU, and each objective uses its own denominator across all chunks.
Groups can split between independent streams to fill optimizer windows, without
splitting their chronological chunks. The final partial window uses its actual
eligible counts. Use
`accumulate_grad_batches=1`; accumulation belongs to the data schedule.
The retired `warmup_events` argument has been removed.

CPU preparation supplies routing indices plus recording, source, row and incoming
ID-history provenance. Each cache retains only compact first-appearance metadata;
dense routing exists only for scheduled chunks. Host timestamp metadata avoids
GPU scalar reads during continuity checks. An independent serial graph/routing/loss oracle lives in test support; the
unused `scan(reference=...)` argument has been removed. Model
execution batches projections and heads across recording banks, then attends
within each stream using local history indices and bounded matrix-product tiles.
Unknown/future ID slots receive zero attention mass, including frames with
entirely empty history.

`num_workers` (default 2) controls CPU preparation; pinned memory defaults to true. Explicitly select zero workers for synchronous CPU diagnostics. `prefetch_factor` (default 2) and
`persistent_workers` (default true) apply only with workers enabled. Workers
never perform CUDA operations. `cuda_prefetch` (default false) opts training into
a main-process loader that stages one future optimizer window on a dedicated
CUDA copy stream; use `pin_memory: true` for asynchronous host transfers. The
loader remains a `DataLoader` for Lightning. CPU execution and the synchronous
path remain available, and loader seeding uses a private RNG. Prefetched windows
count toward the same GPU memory ceiling as model activations.

The official scan computes the transformed time step once and shares it between
cumulative decay and outgoing-state reconstruction, retaining both gradient paths.
At epoch start, the model captures expected source-training recording counts;
each optimizer step compares physical coverage against those counts.

The model clips gradients to norm 1 before each AdamW update. Checkpoints may be
saved only after complete epoch coverage, including source/config identities,
optimizer state (Lightning), and Python/NumPy/PyTorch/CUDA RNG states. Resume via
`config.ckpt_path` starts at the next epoch; missing epoch identity and mid-epoch
resume are rejected. Dropout and all existing model dimensions and objectives
retain their defaults. Production uses the pinned official CUDA operators in
FP32, without compilation or automatic precision changes.

The experimental scheduling presets
`graph_mamba_events_schedule_recording.yml` and
`graph_mamba_events_schedule_interleaved.yml` define a matched 100-epoch pair.
The interleaved schedule preserves per-recording chronological chunks, the
control's optimizer-window chunk counts, and every chunk's original loss
denominators. It distributes normal exposure without duplicating frames or
changing cumulative objective weights. Checkpoint training identity records
the experimental schedule and reference-weighting contract. The default
recording schedule retains its historical checkpoint identity.

Both presets enable `graphids.callbacks.ObjectiveGradientLogger`. It logs every
optimizer window's normalized losses, target counts, recording/chunk identities,
global norm before clipping and clipping scale to
`.graphids/objective-gradients.jsonl`. Every eighth window and the final window
also record separate weighted task-gradient norms and cosine on the shared input,
normalization and temporal layers. Measurement reuses the same forward graph,
retains no gradients on parameters and does not consume RNG draws. The associated
`objective-gradient-metadata.json` records the initial model-state hash so paired
runs can verify identical initialization and fitted buffers. Both presets also
retain a separate full payload-AP-selected checkpoint under `checkpoints/payload/`;
the classifier checkpoint rule is unchanged.

Prepare the pair inside Slurm with `python -m scripts.event_schedule_pair prepare
OUTPUT`, then submit with `python -m scripts.event_schedule_pair submit OUTPUT`.
Preparation freezes one shared source snapshot and both YAML configs and audits
identical chunks, coverage, steps and per-chunk loss weights. Submission queues
four jobs: one shared CUDA gate that tests once and smoke-checks both schedules,
two direct Lightning fits after the gate, and one CPU completeness/comparison
job after both fits terminate. It checks initialization, complete gradient logs
and selected/final source predictions, then reports family/non-DoS metrics and
late-epoch stability. YAML training settings are preserved during preparation.


## Learned temporal and graph context

A shared Mamba stack advances on the chronological **bus message sequence**. Its
output at each event therefore incorporates earlier messages from all observed
IDs. A graph readout uses learned query/key/value attention to the latest
*preceding* Mamba state for each encountered CAN ID. The current event's encoded
state queries those historical node states; its updated temporal state becomes
that ID's memory for subsequent events. Future IDs and future observations are
masked out. Attention learns relationships instead of receiving a graph chosen
from count/change correlations. This differs from the snapshot model's per-ID
clock-tick Mamba streams and its fixed reference-neighbor readout.

These hidden states are learned compression **after** individual messages enter
the network. Raw inputs are not replaced by a hand-selected per-bin payload.
Node and graph-work capacities fail explicitly when exceeded; they never evict
IDs, truncate messages, or merge events. This first version supports one training
or evaluation device. It rejects multi-device configurations rather than silently
padding evaluation or splitting a stream's chronological state across ranks.

## Prediction and learning targets

The supervised head predicts attacker-frame labels with BCE. A separate
normal-only head predicts eight categorical byte distributions from preceding
bus/per-ID states and the arriving frame's header/timing, before that frame's
payload can enter the predictor. Valid observed bytes from independently
verified-normal training recordings supply this objective. It is a simple
factorized byte likelihood, not a joint payload distribution or an operational
fault-state model. Source attack recordings do not train the normal-only loss.

Payload NLL is reported as an uncalibrated anomaly ranking. It does not reuse
snapshot calibration. Both scores remain distinct: an abnormal payload score is
not an assertion of attacker origin. No operational fault labels have been added.
There is no active fusion or fallback rule combining payload NLL with classifier
probability. Checkpoints are selected by aggregate validation classification AP;
the payload head shares the temporal encoder and is not an independent detector.
An observed-frame interface has no prediction unit during complete silence;
absence/suppression detection will require a separately evaluated clock or
next-arrival survival objective. No such objective is implied by frame scores.

The preset retains the reviewed Impala/Silverado source split, filters out target
roles before opening data files, and uses neither target evaluation nor reference
summary features. Reference recordings remain reserved and are not used as query
training examples. Explicit source fitting is:

```bash
gx exp config configs/experiments/graph_mamba_events_source.yml
gx exp submit configs/experiments/graph_mamba_events_source.yml -C ascend
```

Do not interpret this preset as a controlled architecture ablation: event units,
temporal routing, graph construction, supervision granularity, normality targets,
and optimizer-step exposure differ from the snapshot experiment. A subsequent
learning experiment must report frame attribution and common bus-bin comparison
separately, fit calibration on source data only, and retain existing model results
as controls.

## Verification and artifacts

Run tests in Slurm, including `tests/test_event_graph_mamba.py`. They cover exact
payload and row preservation, timestamp ties, empty payloads, unknown labels,
source-only loading, continuous state and exact scored coverage, future-perturbation
causality, current-payload exclusion from forecasting, arbitrary chunk boundaries,
state identity, capacity failures, checkpoint round trips, a Lightning learning
smoke test, and pinned official CUDA versus reference outputs and gradients.

For a complete source-ingestion audit, run in a CPU allocation:

```bash
gx can verify-events --config configs/experiments/graph_mamba_events_source.yml \
  --output "$GRAPHIDS_RUN_ROOT/experimentruns/graph-mamba-events-source-v1/verification/source-input-audit.json"
```

This rereads every selected source query row and checks every cache field against
it, persisting per-record progress and hashes. A failed audit raises and marks the report incomplete. Model evaluation appends bounded chunks to one `scores.bin`
per epoch, plus `index.json` recording physical row offsets, source identities,
exact coverage and frame-level metrics. Incomplete validation is rejected. Thresholds and
snapshot calibration are not silently transferred to the new model.

Evaluation computes categorical per-byte NLL once for publishing ranks and reuses
it in loss logging and anomaly scores. Loss eligibility remains normal-only,
verified, and scored; anomaly scores use the existing payload-support mask.
Sanity checks and non-publishing ranks retain the loss-only path.

`graphids.evaluation.EventScores` owns packed score writing, coverage checks and
exact epoch AP independently of the model and Lightning. The model supplies
the six score columns and logs the returned metrics. Artifact schema 2 stores
little-endian FP64 values in row-major order, with shape/dtype and chunk offsets
in the index; the six score columns and checkpoint identities are unchanged.
`iter_score_chunks` reads complete schema-1 NPZ epochs and schema-2 packed epochs.
Metric scratch space uses local `TMPDIR` rather than the persistent lake.
`scripts/pack_event_scores.py EPOCH --remove-shards` migrates a complete legacy
epoch: it verifies source metadata, exact coverage and the packed-file SHA256
before replacing the index and removing the old shards. Existing metrics are
preserved exactly. Direct artifact
and metric tests live in `tests/test_evaluation.py` and
`tests/test_metrics.py`; end-to-end coverage and checkpoint tests remain
in `tests/test_event_graph_mamba.py`.
The CI `cpu-tests` job includes these direct tests; training and CUDA checks
run through the Slurm gate.

Implementation verification on 2026-10-16 checked all **21,285,666 query frames
across 21 source recordings**, with every cached field matching its CSV row.
CPU regression job `56288831` passed 49 tests (two GPU-only cases skipped).
A100 job `7891355` passed 15 tests, including official/reference kernel parity;
final event-specific checks passed across jobs `7891363` and `7891364` (the latter
corrected a test that checked device placement after Lightning teardown instead
of during training). The complete ingestion audit is CPU job `56288850`.
Machine-readable verification, logs, and an implementation source archive are at
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/graph-mamba-events-source-v1/verification/`.
These are correctness and small learning smoke checks, not a new detection result.


## Bounded implementation gate

Run `python scripts/event_model_gate.py --mode cpu --output <directory>` in a CPU
Slurm allocation. `sbatch scripts/slurm/event_model_gate.sh` requests one A100 for
at most two hours and runs official/reference correctness, source-only benchmarks,
and a tiny complete synthetic fit through `gx exp launch` and Lightning.
It does not run a complete source learning epoch or target evaluation.

The gate resolves defaults from the selected experiment YAML and measures only
requested configurations. The default ten-recording cohort includes both reviewed
vehicles, normal traffic and attacks, with 65,536 scored frames per recording
(655,360 total) and continuous preceding history. Three independently reset
repetitions use identical weights, optimizer, recording histories and RNG.
At the production 16,384-event optimizer window this means 40 updates.

```bash
python scripts/event_model_gate.py --mode gpu --output <external-directory>
# Explicit larger-chunk comparison at a common optimizer window:
python scripts/event_model_gate.py --mode benchmark --chunks 16384 32768 65536 \
  --streams 1 --max-microbatch-events 65536 --effective-events 65536 \
  --events-per-recording 65536 --output <external-directory>
```

Supported overrides include `--workers`, `--cuda-prefetch` / `--no-cuda-prefetch`,
`--chunks`, `--streams`, `--effective-events`, `--max-microbatch-events`,
`--events-per-recording`, `--repeats` and `--no-profiles`. Sweeps must explicitly
raise their microbatch and optimizer-window limits where needed; invalid requests
are errors. OOM configurations are recorded without shrinking them. Correctness
failures abort the gate. Historical `pipeline`, `--pipeline`, control and `--steps`
interfaces have been removed; their original source is preserved externally.

Throughput timing synchronizes at measurement boundaries. Separate profiles
record CUDA-event phases, CPU/CUDA operators, transfers and launch gaps for each
successful requested configuration. The 32 GiB reserved-memory ceiling includes
prefetched tensors. Graph attention uses 256 MiB temporary tiles and Mamba
incoming-state correction retains its 64 MiB bound and official CUDA operators.
The GPU mode also runs a bounded public Lightning fit using production
settings and synthetic source data.

The measured production defaults are 16,384-event chunks, one stream, a
16,384-event optimizer window, two persistent workers, prefetch factor two,
pinned memory, CUDA prefetch off, graph capacity 2,097,152 and FP32. The earlier
full-pipeline measurement was approximately 344k events/s versus 243k for the
serial baseline at equal optimizer exposure, with 3.87 GiB reserved memory.
A larger-chunk comparison at a common 65,536-event optimizer window found 32K
chunks 4.9% slower and 64K chunks 16.7% slower than 16K.

Detailed historical results remain in `docs/empirical-notes/`, including
`2026-10-16-event-batched-pipeline.md` and `2026-10-16-event-larger-chunks.md`.
`docs/empirical-notes/2026-10-16-event-runtime-consolidation.md` records
corrected independent verification: the earlier
`scan(reference=True)` switch did not select a separate graph implementation.
Historical timings remain measurements of their recorded configurations; those
particular parity comparisons were not independent.
