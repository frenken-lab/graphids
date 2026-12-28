# Shared models across vehicles and corpora

The comparison trains one histogram gradient-boosted classifier, one causal GRU,
and one classifier-core GraphIDS network on the same reviewed source population.
Each method shares its weights across source vehicles. Recording histories reset
independently; a state reset does not train another model.

The initial source cohort is CTAT Impala/Silverado: two vehicles in one corpus.
The four `set_0*` folders are all CTAT. Completed studies include three-seed source
repeats, pooled CTAT + HCRL training and a frozen CAN-MIRGU point assessment.
New vehicle/corpus folds require reviewed acquisition groups.

## Matched inputs and measurements

All methods receive the existing model's 51 frame inputs: payload, ID bits,
length and causal timing. Pooled timing fits only verified-normal training
queries. Vehicle names and labels are absent from features. All known-label
training frames are used without resampling; all selection frames are scored.

The neural methods share width, layers, dropout, AdamW, BCE, chronological
recording-key order (chronological within each recording), optimizer-window size
and epoch count. Histories detach between
chunks but continue to recording end. This comparison uses a common training
loop; it does not reproduce historical Lightning training trajectories.
The GRU has a projection, layer normalization, recurrent layers and a classifier.

Neural checkpoints use earliest maximum aggregate source-selection AP. Histogram
boosting uses 100 predeclared iterations, without random internal validation or
early stopping. Its fixed capacity is not selected from a neural epoch grid;
disclose that difference. The initial study has seed 42; completed source repeats
use seeds 42, 43 and 44. Their mixed rankings are recorded in
[publication completion](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-publication-completion.md).

`configs/experiments/shared_vehicle_repeats_v1.json` declares seeds 42, 43 and 44
and adds `graph_mamba_no_graph`. That control uses the same initial parameter
tensors, inputs, BCE, optimizer, recording schedule and checkpoint rule as
GraphIDS. Only graph aggregation/gating is disabled; the temporal readout still
uses layer normalization. Allocated graph parameters remain present but unused
in that control, so equal allocated counts do not imply equal active capacity.
The original three-method configuration remains valid and unchanged.
The training CLI accepts all four source methods, including
`--method graph_mamba_no_graph` when the frozen study declares it. Assessment
retains the original `histogram`, `gru` and `graph_mamba` choices; source controls
do not expand the locked target protocol.

`configs/experiments/shared_multicorpus_v1.json` declares a separate seed-42
CTAT + HCRL Car-Hacking source study. It uses whole original HCRL captures,
publisher T/R labels and exact DLCs; curated train/test pieces cannot cross
roles. HCRL normal/DoS/gear train alongside the unchanged CTAT roles.
All four original attack files reuse an identical 891,068-frame tail, so
the predeclared overlap rule excludes HCRL RPM/fuzzing from source selection.
Selection measures CTAT only; HCRL effectiveness is unmeasured in this study.
The duplicated tail remains disclosed within HCRL training. Pooled normal timing includes both corpora's training;
the normal selection threshold has CTAT exposure only. Corpus-specific AP,
non-DoS AP and operating counts are reported. This is pooled source development;
held-out-corpus assessment still needs a separate eligible corpus and roster.

Report aggregate/non-DoS AP, family/recording/vehicle AP, macro averages, recall,
all-negative FP and verified-normal FP. Source thresholds use verified-normal
source selection at 0.01% empirical frame FPR. This is development calibration,
not an independent guarantee. Spans are recording exposure, not operational
incident/alert counts or proof of independent driving hours.

## Commands and artifacts

The CLI delegates to `graphids/comparison/study.py` for configuration/study
preparation and `graphids/comparison/training.py` for fitting. Shared causal
chunk execution, score publication and population metrics live in
`graphids/comparison/execution.py`; transfer checks and assessment live in
`graphids/comparison/assessment.py`. CPU feature construction lives in
`graphids/data/frame_features.py`. Import Python interfaces from these owners;
the CLI handlers parse and dispatch commands. See the
[module map](../responsibilities.md) for the provenance-review owners.
`graphids/comparison/methods.py` shares source method names between configuration
and CLI discovery without importing numerical code; its separate assessment
enum preserves the locked three-method interface.

Assessment and audit replay use the same `load_model` checkpoint/timing loader
and `score_recording` execution path. A bounded replay supplies `row_limit` while
retaining the original chunk size and recording reset. Reporting, paired analysis
and audit use `load_scores` to verify hash, physical-row identity, finite values,
float32 dtype and exact vector shape. Metrics compute each recording's ranking
and threshold counts in one call. The shared reviewed-roster schemas live in
`graphids/data/recordings.py`; each assessment protocol retains its own admission
and calibration rules.

Install `uv sync --extra dev --extra comparison`; add the Mamba extra in the CUDA
environment. Run data work/tests inside Slurm. Use a new output directory.

```bash
python -m graphids comparison prepare \
  configs/experiments/shared_vehicle_comparison.json /new/path/study
python -m graphids comparison verify /new/path/study
python -m graphids comparison train /new/path/study --method histogram
python -m graphids comparison train /new/path/study --method gru --device cuda
python -m graphids comparison train /new/path/study --method graph_mamba --device cuda
python -m graphids comparison report /new/path/study
python -m graphids comparison report /new/path/study \
  --output /new/path/source-summary.json
```

Preparation freezes source, dependencies, configuration, source-only manifest and
raw/cache hashes. Reserved targets are not opened. Run jobs from the prepared
study's `source` directory. Full neural fits follow the bounded CUDA gate, which
includes an independent serial graph output/state/gradient oracle. CPU checks
cover feature parity, causality and a complete synthetic three-method assessment.
Tree feature matrices are temporary. Neural fits retain selected scores and
checkpoint, the latest checkpoint and small epoch summaries; event caches are shared.

The `report --output` command uses `graphids/comparison/reporting.py` to verify completed
reports against the frozen study, data and artifact hashes. It checks physical-row
coverage, the earliest-maximum-AP checkpoint rule, complete epoch exposure and
the source-normal threshold, then recomputes every saved metric from selected
scores and reviewed labels. It publishes seed means, sample standard deviations,
ranges and paired GraphIDS-minus-control differences only for complete declared
seed sets. Missing fits remain explicit; no best partial seed is substituted.
These are descriptive source-development statistics, not acquisition confidence
intervals. Recomputing saved scores is separate from replaying inference from
the selected checkpoint; the [source-result review](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-12-source-results-review.md)
records the latter's exact-value and exact-decision checks.

Selected-checkpoint replay must also preserve the original execution platform.
The December 15 audit finds a one-cell float64 timing spread difference of
`1.1102230246251565e-16` between CPU and GPU compute hosts, despite exact ID and
source identities. The CPU tree and GPU neural workers each reconstruct their
own fitted timing profile exactly. This does not justify accepting a tolerance
or replacing the saved profile. Preserve the failed cross-platform receipt.

The `replay-summary` command closes complete method/seed coverage across those
workers. It verifies the original plan/worker and study identities, all source
report/model/score hashes, exact physical-row coverage, zero score/decision
differences and hashes of replayed float32 values. Missing, failed, duplicate or
different-plan workers cannot certify a complete study:

```bash
python -m graphids comparison replay-summary /path/study \
  --receipt /path/cpu-tree/replay.json \
  --receipt /path/gpu-graph/replay.json \
  --receipt /path/gpu-gru/replay.json \
  --output /new/path/complete-replay.json
```

This command aggregates successful inference receipts; `report --output` separately
recomputes metrics and checkpoint-selection rules. Neither performs target
assessment or proves deterministic refitting.

## Independent transfer

The generated `assessment-roster-template.json` uses `AssessmentRoster` and
approves no traffic. Reviewed groups must cover all source acquisitions; fitting,
selection, calibration and evaluation groups must be disjoint, including known
replay/derivation links. Reviewer evidence and ingestion/use disclosure are required.
Deleting old cache tensors does not clear historical inspection.

```bash
python -m graphids comparison readiness /new/path/study \
  --roster /reviewed/roster.json --mode frozen --axis vehicle
python -m graphids comparison assess /new/path/study \
  --method gru --roster /reviewed/roster.json --mode frozen --axis vehicle \
  --device cuda --output /new/path/assessment
```

`frozen` retains the source threshold and never opens target calibration traffic.
`normal_calibrated` fits only a score threshold per target vehicle using separate
verified-normal acquisitions. Both freeze weights and timing profiles. No novelty
or statistical specialist is added to an individual learned model.

`--axis corpus` additionally requires a distinct corpus and held-out vehicle.
Use `--corpus-map` with reviewed dataset-to-corpus identities when adding corpora;
the mapping is recorded in the protocol. New recordings must satisfy the canonical
CSV/manifest contract after ingestion review. Thresholds publish before attack
scoring; score arrays bind exact recording/digest/row coverage. Prior inspection
is disclosed. Repeated folds and paired acquisition-level uncertainty remain
necessary for publication claims once independent acquisitions are available.

The [December 12 review](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-12-transfer-assessment-review.md)
locks all three completed checkpoints and source thresholds under
`configs/experiments/shared_transfer_assessment_v1.json`. It specifies the paired
acquisition-level analysis before any target scores. The later CAN-MIRGU paired
audit reports insufficient acquisition support without a confidence interval.
The accompanying ROAD proposal is not an approved roster: full
frame-format QC passes, but sender-label evidence, original acquisition groups
and project prior-use disclosure remain unresolved.

The acquisition bootstrap is implemented in `graphids/comparison/uncertainty.py`
and checked against literal acquisition resampling and an independent weighted-AP
implementation. It closes overlapping replay/derivation groups transitively,
pairs draws across all three locked methods, stratifies by vehicle, recomputes
pooled non-DoS AP, and reports insufficient support without intervals when the
protocol's minimum support is absent.

The [CAN-MIRGU preparation](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-mirgu-evaluation-preparation.md)
checks all 38 original injection/benign files without scoring models. Its strict
parser preserves publisher binary labels, physical order, equal timestamps and
serialized payload lengths. Clock regressions, malformed frames, mixed interfaces
and positive labels in a declared benign capture reject canonical publication.
Metadata inspection preserves raw bytes and every duplicate key occurrence;
it does not reconstruct missing labels or intervals.

```bash
python -m graphids can review-mirgu /frozen/plan.json \
  /completed/download-receipt.json /new/path/ingestion --workers 4
```

The [December 15 frozen assessment review](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md)
records the owner's disclosure of earlier HCRL/CTAT use and no earlier CAN-MIRGU
use. The completed point assessment covers 37 recordings and 121,028,289 frames;
the mixed DoS/fuzzing capture was excluded from the non-DoS endpoint before scoring.
GraphIDS non-DoS AP is 0.001419, with 75.0383% benign-frame false positives at its
source threshold. Prior ingestion inspection stays disclosed and `untouched=false`.
All targets share one conservative acquisition group because original session
identities remain unresolved. Acquisition intervals and independent normal
calibration remain unavailable. This observed population cannot become untouched
confirmation for later development.

For a declared execution-capacity increase, `assess --execution-limits limits.json`
accepts only integer `node_capacity` and `max_graph_tokens` values at least as
large as the original 512 / 8,388,608 guards. The file must already appear in the
roster's hash-bound review evidence. These values change rejection guards,
not learned dimensions or routing arithmetic. The assessment protocol records
the declaration, and paired analysis requires the same declaration across all
methods. Original defaults, model bytes, timing profiles, thresholds and chunk
length stay fixed. Declare and verify such a resource amendment before target
scoring, rather than dropping identifiers or incompatible recordings.

After three eligible assessments of the same roster and condition exist:

```bash
python -m graphids comparison uncertainty /original/locked/study \
  --protocol configs/experiments/shared_transfer_assessment_v1.json \
  --roster /reviewed/roster.json \
  --graph-mamba /assessment/graph --gru /assessment/gru \
  --histogram /assessment/tree --output /new/path/uncertainty.json
```

For a corpus assessment, supply the same `--corpus-map` used in scoring.
Analysis verifies eligibility, locked model/timing identities, reviewer evidence,
recording hashes and exact paired physical-row score coverage. It cannot turn
source reuse into independent confirmation. The selected checkpoint/threshold
locks remain the original seed-42 three-method protocol.

Reconcile retained historical metadata inside Slurm without reading target scores:

```bash
python -m graphids can review-inputs \
  --inventory docs/drafts/evaluation-review/identity-corrected-inventory.json \
  --cache-root /path/to/retained/cache \
  --database /path/to/mlflow.db \
  --output /new/path/metadata-review
```

Exact hashes in a prepared manifest establish declared inputs. Directory metadata
and metric names are weaker evidence; neither proves each file was scored, and
missing references do not establish untouched acquisitions.
