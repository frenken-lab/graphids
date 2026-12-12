# Shared models across vehicles and corpora

The comparison trains one histogram gradient-boosted classifier, one causal GRU,
and one classifier-core GraphIDS network on the same reviewed source population.
Each method shares its weights across source vehicles. Recording histories reset
independently; a state reset does not train another model.

The initial cohort is CTAT Impala/Silverado: two vehicles in one corpus, with no
approved independent target roster. The four `set_0*` folders are all CTAT, not
four corpora. New vehicle/corpus folds require reviewed acquisition groups.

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
disclose that difference. The initial study has seed 42; repeatability requires
additional independently declared seeds.

Report aggregate/non-DoS AP, family/recording/vehicle AP, macro averages, recall,
all-negative FP and verified-normal FP. Source thresholds use verified-normal
source selection at 0.01% empirical frame FPR. This is development calibration,
not an independent guarantee. Spans are recording exposure, not operational
incident/alert counts or proof of independent driving hours.

## Commands and artifacts

The CLI delegates to `graphids/exp/comparison.py` for configuration/study
preparation and `graphids/exp/comparison_training.py` for fitting. Shared causal
chunk execution, score publication and population metrics live in
`graphids/comparison.py`; transfer checks and assessment live in
`graphids/comparison_assessment.py`. CPU feature construction lives in
`graphids/data/frame_features.py`. Import Python interfaces from these owners;
the scripts only parse and dispatch commands. See the
[module map](../responsibilities.md) for the provenance-review owners.

Install `uv sync --extra dev --extra comparison`; add the Mamba extra in the CUDA
environment. Run data work/tests inside Slurm. Use a new output directory.

```bash
python -m scripts.shared_vehicle_comparison prepare \
  configs/experiments/shared_vehicle_comparison.json /new/path/study
python -m scripts.shared_vehicle_comparison verify /new/path/study
python -m scripts.shared_vehicle_comparison train /new/path/study --method histogram
python -m scripts.shared_vehicle_comparison train /new/path/study --method gru --device cuda
python -m scripts.shared_vehicle_comparison train /new/path/study --method graph_mamba --device cuda
python -m scripts.shared_vehicle_comparison report /new/path/study
```

Preparation freezes source, dependencies, configuration, source-only manifest and
raw/cache hashes. Reserved targets are not opened. Run jobs from the prepared
study's `source` directory. Full neural fits follow the bounded CUDA gate, which
includes an independent serial graph output/state/gradient oracle. CPU checks
cover feature parity, causality and a complete synthetic three-method assessment.
Tree feature matrices are temporary. Neural fits retain selected scores and
checkpoint, the latest checkpoint and small epoch summaries; event caches are shared.

## Independent transfer

The generated `assessment-roster-template.json` uses `AssessmentRoster` and
approves no traffic. Reviewed groups must cover all source acquisitions; fitting,
selection, calibration and evaluation groups must be disjoint, including known
replay/derivation links. Reviewer evidence and ingestion/use disclosure are required.
Deleting old cache tensors does not clear historical inspection.

```bash
python -m scripts.shared_vehicle_comparison readiness /new/path/study \
  --roster /reviewed/roster.json --mode frozen --axis vehicle
python -m scripts.shared_vehicle_comparison assess /new/path/study \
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

The [December 12 review](../empirical-notes/2026-12-12-transfer-assessment-review.md)
locks all three completed checkpoints and source thresholds under
`configs/experiments/shared_transfer_assessment_v1.json`. It specifies the paired
acquisition-level analysis before any target scores. Those uncertainty calculations
have not run. The accompanying ROAD proposal is not an approved roster: full
frame-format QC passes, but sender-label evidence, original acquisition groups
and project prior-use disclosure remain unresolved.

Reconcile retained historical metadata inside Slurm without reading target scores:

```bash
python -m scripts.event_transfer_review \
  --inventory docs/drafts/evaluation-review/identity-corrected-inventory.json \
  --cache-root /path/to/retained/cache \
  --database /path/to/mlflow.db \
  --output /new/path/metadata-review
```

Exact hashes in a prepared manifest establish declared inputs. Directory metadata
and metric names are weaker evidence; neither proves each file was scored, and
missing references do not establish untouched acquisitions.
