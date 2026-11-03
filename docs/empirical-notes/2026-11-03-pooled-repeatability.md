# Pooled repeatability and source audit — November 3, 2026

## Current decision and execution

Keep the pooled schema-2 preset and the previously selected checkpoint. Seeds
43/44 are submitted as fresh 25-epoch repeats of the fresh seed-42 pooled control
from the vehicle-normalizer experiment. **Repeat learning results are pending.**
Scoped normalization remains experimental. No architecture or objective changed.

Scheduler status rechecked **2026-11-03 18:04 UTC**: both CUDA gates completed
with exit code 0; both fits remain pending for priority, their completeness reports
remain pending dependencies, and comparison **8290269** remains pending dependency.

Evidence root:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/event-pooled-repeat-20261103T165736Z/`.

Preparation job **56977286** matched both expanded repeat configs to the fresh
seed-42 control, excluding seed, experiment/git identity and the relocated
identical manifest. Full manifests and training-cohort reports match exactly.
Each repeat retains 8,526,701 training frames and 12,758,965 validation frames per
epoch, pooled timing, one stream, ordinary BCE, the joint normal-byte objective
and the original aggregate-AP checkpoint-selection rule.

| Seed | CUDA gate | Fit | Completeness report | Learning result |
| --- | --- | --- | --- | --- |
| 42 | 8277819 | 8277820 | 8277821 | Existing fresh pooled control |
| 43 | 8290195 | 8290196 | 8290197 | Pending scheduler priority |
| 44 | 8290198 | 8290199 | 8290200 | Pending scheduler priority |

Both new CUDA gates completed successfully with **200 tests**, including the
public checkpoint-loading correction. No new training result is inferred from
these gates. Three-seed comparison job **8290269** depends on both completeness
reports and will write `comparison/repeat-results.json` and
`comparison/repeat-results.md`. It rejects incomplete fits, changed cohorts or
configs, invalid checkpoints and predictions that fail source-row alignment.

Only the checkpoint-loading correction differs in runtime code from the fresh
seed-42 control: normalizer preparation defaults to fitting for fresh runs, and
passes `fit_normalizers=False` only on built-in checkpoint resume/test. The fresh
fit path is unchanged. Older historical execution is not a controlled seed repeat.

## Completed fresh seed-42 source report

[event_repeat_report.py](../../scripts/event_repeat_report.py) computes family and
non-DoS results from complete saved predictions, using the reviewed manifest's
`attack_families` annotations. It never infers model features from file names.
Every subgroup uses its seed's single aggregate-AP-selected epoch, with earliest
epoch tie breaking. It checks the checkpoint source digest against the same
source-only metadata subset used by the datamodule, including reference metadata
without opening reference files for fitting or scoring.

CPU job **56977390** passed **178 CPU tests**, with 28 compute/CUDA cases deselected,
then reproduced every saved aggregate and recording metric for the fresh pooled
seed-42 control. It verified selected/final checkpoint SHA sidecars, actual saved
epochs, every epoch's prediction size/coverage and selected/final score hashes.
The resulting artifacts are `seed42-diagnostics-v2/repeat-results.json` and
`seed42-diagnostics-v2/repeat-results.md`.

| Fresh pooled seed 42, selected epoch 24 | Classification AP |
| --- | ---: |
| Aggregate | 0.947571 |
| Recording macro, nine mixed-class recordings | 0.482980 |
| Family macro, seven mixed-class reviewed families | 0.453319 |
| Non-DoS | 0.596181 |

Non-DoS excludes whole reviewed DoS captures and retains both normal captures:
**11,758,892 frames, 4,606 positives and 11,754,286 negatives**. Payload AP is
**0.319775** on 11,758,880 supported frames; the twelve unsupported positives
remain in budgeted-recall denominators. Classification AP on that exact payload
support is 0.597541, separate from full-cohort non-DoS classification AP.

The detailed JSON retains training-family exposure, head/common-support metrics,
positive/negative/unknown score distributions, first-seen and timing-support
counts, and classifier/payload disagreement. Thresholds at empirical normal-frame
budgets use only verified-normal selection-validation captures and conservative
ties. They are diagnostic thresholds, not calibrated alerts/hour.

Final CPU job **56977789** passed **179 tests**, with 28 compute/CUDA cases
deselected, in 69.86 seconds. The seven focused report/provenance tests include
an exact pinned file relocation check and target-exclusion tripwires. An earlier
unchanged rerun on p0035 was cancelled after stalling in local scratch-file I/O;
the successful rerun used the node that completed the source audit.
Ruff, formatting, diff checks, documentation lint and the strict documentation
build pass.

## Source provenance and historical-winner follow-up

[event_source_audit.py](../../scripts/event_source_audit.py) reconstructs the
reviewed source grouping from aliases, sampled-reuse components and acquisition
overlap in the same physical/replay bus domain. The source metadata matches
**25 source records in 21 capture groups**. Reference roles stay unchanged.
Reserved target files are excluded before any recording/upstream file access.

Twelve of the 38 source-query upstream files were missing under older evidence
directories. Source-audit job **56977435** recovers the files into the new evidence
root at their original pinned commits; relocation must retain URL, repository,
commit, source identity and SHA256. It rechecks curator frame/label correspondence
against original logs and reproduces clock repairs into temporary scratch files.
The seven focused report/provenance tests passed. Job **56977435** completed
successfully in **5m54s**: all **21 query recordings and 38 upstream files** pass
the re-audit, including exact reproduction of every recorded clock repair.
`source-audit.json` retains per-recording source pins, grouping, correspondence,
repair evidence, review/input hashes and the explicit remaining limitations.

For the current reviewed derived captures, the clock audit reproduces:

| Silverado capture | Corrected timestamps | Moved rows in stable merge | Maximum correction |
| --- | ---: | ---: | ---: |
| force-neutral-4 | 2 | 10 | 46.9 microseconds |
| double-4 | 0 | 8 | 0 |
| fuzzing-4 | No repair | No repair | No repair |

These are the existing per-interface-repair/stable-merge artifacts bound by the
active manifest. Earlier diagnostic notes quoted a preliminary prefix-maximum
clock summary; those counts describe a different repair procedure. This re-audit
reproduces the active derived hashes and does not change any training input.

Historical diagnosis job **56977454** completed the expanded saved-winner failure
report for all nine attack recordings with explicit same-vehicle/family training
matches, plus reviewed-family and non-DoS summaries. All 12,758,965 physical
prediction rows align; every original aggregate and recording metric reproduces.
Destinations are
`historical-failures/report.json`, `historical-failures/report.md` and
`historical-groups.json`. This is a separate historical reference, not another
seed in the controlled repeat comparison.

| Source classification metric | Historical selected epoch 25 | Fresh pooled seed 42, epoch 24 |
| --- | ---: | ---: |
| Aggregate AP | 0.925671 | 0.947571 |
| Non-DoS AP | 0.598165 | 0.596181 |
| Recording macro AP | 0.504552 | 0.482980 |
| Family macro AP | 0.495885 | 0.453319 |

Fresh aggregate improvement is not accompanied by a non-DoS or macro-AP gain.
Non-DoS payload AP also falls from 0.531374 to 0.319775 on identical support.
These executions differ; this comparison does not isolate a cause or estimate
controlled seed variation. It supports retaining the existing checkpoint while
waiting for the actual fresh-recipe repeats.

The existing validation cohort has already selected models and epochs. No
independent calibration or confirmation captures are available in the reviewed
source-role contract. Pinned curator/replay label correspondence does not supply
separately trusted incident intervals, and sampled reuse checks do not prove
independent driving trips. An independent ground-truth/confirmation audit remains
open. No frame-IID confidence interval, target-normal adaptation or checkpoint
promotion is authorized by these diagnostics.

## Inspection and reproduction

Use the existing prepared suites; do not prepare over them or resubmit them.

```bash
python -m scripts.event_quality_suite status ROOT/seed43
python -m scripts.event_quality_suite status ROOT/seed44

# Inside a CPU Slurm allocation, after all fits/reports finish; OUTPUT is new.
python -m scripts.event_repeat_report \
  --suite FRESH_SEED42_POOLED --suite ROOT/seed43 --suite ROOT/seed44 \
  --output OUTPUT
python -m scripts.event_source_audit \
  --manifest ROOT/seed43/training-manifest.json --review-root REVIEW_ROOT \
  --upstream-index ROOT/recovered-upstream/sources.json --output NEW_AUDIT.json
```

The evidence root retains preparation/submission receipts, `protocol.json`,
source/dependency hashes and immutable analysis snapshots. Failed early analysis
attempts are retained separately; they did not modify frozen training runs or
replace completed evidence.
