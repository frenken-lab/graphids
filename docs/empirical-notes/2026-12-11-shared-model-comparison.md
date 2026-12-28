# Shared-model source comparison — December 11, 2026

The user authorized a comparison of one pooled boosted-tree model, one small
causal temporal model and GraphIDS, followed by distinct frozen and
normal-calibrated transfer assessments. The [implementation guide](../reference/shared-vehicle-comparison.md)
describes the shared frame interface, split requirements and commands.

## Initial cohort and limits

The frozen development study uses the existing reviewed CTAT Impala/Silverado
population: **8,526,701 training frames**, **12,758,965 selection frames**,
**21 query recordings**. All methods use all known-label training frames without
class resampling. They share 51 frame inputs and normal-training pooled timing.
This is two vehicles in **one corpus**, not completed multi-corpus training or
independent transfer. No target recording is approved by preparation.

The initial seed is 42. Neural fits use 100 epochs, BCE and matched AdamW,
width/layers/dropout and accumulation settings. Their checkpoint rule is earliest
maximum aggregate selection AP. Histogram boosting fixes 100 iterations without
internal random validation/early stopping. The model classes therefore have
different capacity-selection budgets; report this distinction.

## Completed histogram result

CPU job **58333566** completed the full source fit and selection scoring. The
overall measured runtime is **133.722 seconds**; Slurm elapsed is 2m25s including
job startup. At a source-normal threshold of **0.000025871786419884302**:

| Endpoint | Source development result |
| --- | ---: |
| Aggregate AP | 0.7188785445800963 |
| Non-DoS AP | 0.460588014141025 |
| Non-DoS TP / positives | 2,975 / 4,606 (64.5897%) |
| DoS TP / positives | 25,156 / 31,878 |
| All-negative FP / negatives | 4,644 / 12,722,481 |
| Verified-normal FP / frames | 324 / 3,248,139 |
| Family macro AP | 0.3955522259444889 |
| Recording macro AP | 0.44303094857900654 |

These are frame metrics on reused source selection, not independent confirmation.
The source normal budget does not cap negatives inside attack recordings. This
individual learned model has no novelty/timing-specialist OR branch, so its
result is not a matched comparison with the older composed detector.

The initial frozen runner's histogram epoch `fit_seconds` timer starts after its
fit and is not a valid histogram training measurement. Use the full-run runtime
above. Working code corrects that timer for future studies; existing artifacts
are preserved, with no invented replacement timing.

## Completed neural comparison — December 12 update

Both neural jobs completed with exit code `0:0`: **9002842** (GraphIDS, Slurm
elapsed 1h41m33s) and **9002843** (GRU, 2h15m30s). Each finished all 100 epochs
with seed 42 and one shared set of weights across both vehicles. The comparison
report is `complete`, with no missing methods. On December 12, the report-bound
model, history, score-index, study and timing hashes were rechecked for all three
methods; all 15 matched. This checks artifact identity, not independent metric
recomputation.

| Method | Aggregate AP | Non-DoS AP | Non-DoS TP / 4,606 | All-negative FP | DoS TP / 31,878 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram | 0.718879 | 0.460588 | 2,975 (64.59%) | 4,644 | 25,156 |
| GraphIDS core | 0.980769 | 0.742905 | 3,639 (79.01%) | 2,804 | 31,833 |
| Causal GRU | 0.962133 | 0.696177 | 3,880 (84.24%) | 8,051 | 31,873 |

Each method's source threshold produces **324 FP / 3,248,139 verified-normal
frames**, within the same 0.01% normal-frame budget. All-negative FP additionally
include labeled negative frames inside attack recordings. AP uses continuous
scores, while TP/FP counts use the source threshold.

GraphIDS has the strongest aggregate and non-DoS AP and the fewest all-negative
FP. Relative to GraphIDS, the GRU detects 241 additional non-DoS frames and 40
additional DoS frames at the cost of 5,247 additional FP. GraphIDS uses 322,945
parameters and peaks at 3,271,207,936 CUDA bytes; GRU uses 205,185 parameters and
358,328,320 CUDA bytes. Full-run measured runtimes, including repeated selection
scoring, are 6,087.288s and 8,112.726s respectively. These are not inference
throughput measurements. Selected checkpoints are epochs 99 and 96 (one-based).

Family weaknesses remain substantial: GraphIDS detects only **5/356 double
spoofing** frames and **1/172 fuzzing** frames; GRU detects 5/356 and 4/172.
Neither individual model includes the older detector's novelty/timing branches.
These single-seed, reused source-selection results support a development
comparison, not a publication claim of independent or multi-corpus generalization.
The next evaluation requirement is an approved acquisition-independent roster;
the current template still approves zero targets.

## Verification and fit protocol

Preparation job **58333516** passed **244 CPU tests**, four focused complete
workflow tests, Ruff, format checks, docs lint, a strict documentation build,
source/cache hashing and an offline readiness check. The synthetic workflow
trains all three models and assesses each in frozen/normal-calibrated conditions.

CUDA gate **9002832** passed the independent serial graph output/state/gradient
oracle and GRU streaming/gradient check. Its bounded source-prefix benchmark
trained on **262,144 frames per method**, covering normal and attack prefixes
from both source vehicles. GRU measured 4.293s and GraphIDS 1.263s for these
prefixes. These timings exclude full selection, metrics and later epochs; they
are resource estimates, not deployment throughput results.

Earlier CUDA jobs **9002816/9002825** caught errors in the new test: an unnecessary
NumPy-to-Torch conversion and a cuDNN backward check using an evaluation-mode
forward. Supplemental test snapshots and correction receipts preserve both
failures. Model code and numerical tolerances were not changed to pass the gate.

The authorized full source fits used **9002842** (GraphIDS, 4h limit) and
**9002843** (GRU, 12h limit), each one A100 and seed 42, with the immutable
prepared runtime. Both are now complete as reported above. `status.json`,
`history.json` and Slurm accounting preserve completion evidence.

## Artifacts and remaining evaluation

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/shared-comparison-20261211T172048Z/
  preparation.log
  cuda-gate-v2.log
  neural-jobs.json
  study/study.json
  study/source/
  study/histogram-seed42/report.json
  study/graph_mamba-seed42/report.json
  study/gru-seed42/report.json
  study/comparison.json
  study/assessment-roster-template.json
```

The template remains `not_ready`: approved normal/attack evaluation recordings,
complete source acquisition/replay groups and hash-bound reviewer evidence are
missing. Existing CTAT aliases cannot become separate corpora. Any additional
source corpus needs an ingestion/provenance review and a new frozen study;
independent evaluation additionally needs acquisition independence and prior-use
disclosure. Paired acquisition-level uncertainty remains outstanding.

The [storage cleanup](2026-12-11-storage-cleanup.md) freed 431.39 GiB, preserving
raw traffic and active evidence. All 19 original publication/provenance artifact
hashes were rechecked unchanged. This comparison retains selected neural scores
and bounded checkpoints; temporary tree feature matrices have been removed.
