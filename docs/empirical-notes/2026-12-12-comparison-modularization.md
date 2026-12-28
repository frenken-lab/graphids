# Comparison and review modularization — December 12, 2026

The shared-model comparison and provenance reviews now use the domain owners in
the [module map](../responsibilities.md). CLI commands and existing artifact keys
remain stable. Completed studies, checkpoints and checked-in evidence bundles
were not regenerated.

## Consolidation

| Entry point | Before | After | Library owners |
| --- | ---: | ---: | --- |
| `scripts/shared_vehicle_comparison.py` | 940 lines | 82 lines | `exp/comparison`, `exp/comparison_training`, `comparison`, `comparison_assessment`, `data/frame_features` |
| `scripts/event_transfer_review.py` | 270 lines | 34 lines | `data/inspection` |
| `scripts/event_evaluation_review.py` | 307 lines | 22 lines | `data/provenance`, `data/inventory` |

Training, prefix benchmarking and inference share `forward_chunk`, with explicit
state detachment at training chunk boundaries. Source selection and assessment
share physical-row score publication. `train_epoch` owns chronological recording
resets and optimizer accumulation windows. Model construction and comparison
configuration belong to the frozen-study owner.

`graphids/artifacts.py` owns hash-bound file identities for comparison, detector
and review code. Metadata reviews no longer depend on executable scripts or
detector/model imports. The acquisition-group closure formerly embedded in the
publication exporter is shared by that exporter and provenance review. Review
reports bind both the CLI identity and the moved library implementation.

The former `graphids/shared_comparison.py` was removed after its active consumers
moved to the owning modules. No catch-all compatibility facade was introduced.
Frozen historical source snapshots retain their original files and imports.

## Verification

- CPU job **58348089** captured the pre-refactor synthetic three-method study and
  both assessment modes from an immutable copy of the working code.
- CPU job **58348120** passed **25 focused tests**, including the complete
  synthetic study/assessment workflow. It captured the same post-refactor study.
  Selected epochs, parameter tensor bytes, history metrics, source/calibrated
  thresholds and saved score-file bytes match exactly for all three methods.
  Runtime measurements and path-bound provenance differ and are not compared as
  numerical outputs.
- CPU job **58348136** passed **246 tests**, with 47 GPU/Slurm cases deselected,
  plus Ruff, formatting of all 37 changed Python files, CLI help, documentation
  lint and a strict site build. The focused Slurm-marked synthetic workflow above
  covers its deliberately excluded training path.
- CUDA job **9015814** passed the shared chunk function's official graph
  output/state/gradient comparison against the independent serial oracle and
  GRU chunked inference/training checks.
- CPU job **58348149** reproduced all 12 frozen vehicle corrections, the
  232-record inventory projection, historical summary and retained cache
  declarations exactly. Fresh-process imports confirm metadata reviews do not
  import Torch.

All **28 checked-in bundle artifacts** across the historical publication,
provenance and transfer-review bundles, plus **15 run artifact identities**,
rechecked unchanged. All four transfer mode/axis combinations still reject the
pending roster. There was no new full fit or real target assessment.

External receipts:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/comparison-modularization-20261212T142934Z/
  baseline-sha256.json
  baseline/
  before/numerical-results.json
  after/numerical-results.json
  focused.log
  cuda.log
  validation.log
  verification.json
  metadata-parity.json
  completion.json
```
