# Independent detector research pipeline

The pipeline combines an independently trained classifier with fixed ID novelty
and, when development evidence supports it, one normal-behavior specialist.
It evaluates frame decisions offline. Live ingestion, missing-message timers,
incident grouping and new neural training are outside this implementation.

The classifier and specialists retain separate parameters and scores. A frozen OR
policy produces binary frame decisions and component reason flags. Its output is
not a calibrated attack probability. Historical joint and single-task models
remain comparators with their original implementation and checkpoint identities.

## Frozen components

| Component | Training/profile source | Abstention |
| --- | --- | --- |
| Classifier | Original supervised source fit | Requires complete frame scores |
| ID novelty | Vehicle-local normal-training ID union | Unprofiled vehicle |
| Gap deviation | Existing vehicle-local robust normal-training statistics | Unknown vehicle, unsupported ID or first occurrence |
| Marginal/transition bytes | Frozen normal-training sparse byte counts | Unprofiled vehicle, unverified/missing payload or untrained byte position |
| Neural payload comparator | Original per-head selected historical fit | Original payload support |

All profiles use verified-normal `train_query` captures only. Labels are absent
from detector evidence and policy application. Observations advance causal
history without updating fitted statistics. History resets per recording and
continues across computational chunks. Transition smoothing and timing support
retain the existing controls' definitions.

## Historical source selection

Frozen systems record the source protocol that selected their components.
The archived development objective is non-DoS frame recall at **0.01% empirical
verified-normal frame FPR**. The report also uses the existing 0%, 0.001% and 0.1%
budgets. Each budget permits `floor(rate * normal_frames)` false-positive frames.
Novelty consumes its allowance first. Continuous thresholds divide the remainder
between classifier and one specialist, with specialist shares
`0, 0.1, 0.25, 0.5, 0.75, 1`. A zero share sets a zero-FP threshold on
normal fitting data; it does not disable the component on attack observations.
Tied scores remain together. Unsupported observations
never trigger, but remain in exposure and recall denominators. Novelty can make a
combination infeasible; no fallback silently changes the selected components.

A specialist is eligible only when it strictly increases non-DoS TP over
classifier plus novelty and does not lose DoS TP relative to classifier alone.
Selection maximizes non-DoS TP, then minimizes all-negative FP and component count,
then uses lexical candidate ID. Classifier alone is always a candidate. This is
reused-source development selection, not independent confirmation.

## Historical source development

The earlier source-composition, refinement, additive/context and bundle-export
launchers are retired. Their full source, configurations, tests and this guide's
original recipes are retained in the
[December 16 workflow archive](snapshot-archive.md#source-workflow-retirement).
Current policy, frozen-profile scoring and assessment modules consume existing
systems. Source grid search, profile fitting/publication and packed-score
conversion helpers are also retired; see the
[December 17 archive](snapshot-archive.md#detector-source-helper-retirement).
The unused adjacent-byte research scorer and source-only diagnostic analyses
are also archived, with their own tests and original presets; see the
[research reduction record](snapshot-archive.md#research-reduction).

## Approved assessment roster

Copy `configs/recording_reviews/detector_assessment_v1.json` to a new reviewed
roster. Its empty defaults deliberately return `not_ready`. Supply:

- `source_manifest_digest` from the system; a named `reviewer`; and
  `review_evidence` entries containing absolute metadata paths and SHA256 hashes.
- `source_groups`: every source-manifest recording key mapped to its reviewed
  original acquisition and replay-base group identifiers. Include all known
  derived/reuse links; missing links do not establish independence.
- `records`: objects with a standard `Recording` under `recording`, plus `family`,
  `modality` (`normal` or `injection` for this primary assessment),
  `role` (`calibration` or `evaluation`), `relationship` (`known_vehicle` or
  `held_out_vehicle`), and `acquisition_groups`.
- Explicit `approved`, `ingestion_reviewed` and `prior_use_disclosed` flags for
  every entry. `untouched` defaults false and is reported separately.

`recording` contains the existing required key, dataset, vehicle, session, absolute
CSV path, content SHA256, role and provenance fields. Calibration records use
`target_calibration`, must be verified normal, and must belong to source vehicles.
Evaluation records use `target_normal_test` or `target_attack_test`. Normal
exposure uses family `normal` with verified-normal provenance. Attack families
are reporting annotations; use `dos` for DoS. Suppression and masquerade are
rejected from this primary frame assessment and need a separate stress-case
protocol. Their zero frame labels do not establish normal exposure.

The assessment roster is separate from the source manifest so independent
known-vehicle acquisitions can be assessed without weakening the historical
held-out-vehicle manifest rules. Source content, source sessions, acquisition
groups and replay bases cannot overlap assessment. Calibration/evaluation groups
cannot overlap each other. File hashes and vehicle labels alone do not approve
an acquisition. The reviewer owns that decision; the software validates and
records it.

## Prepare, calibrate and evaluate

Preparation is metadata-only and does not require a Slurm allocation:

```bash
python -m graphids detector prepare \
  --system /path/to/detector-study/system.json \
  --system-sha256 EXPECTED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --phase evaluation --output /new/path/readiness
```

Run calibration/evaluation inside a suitable Slurm allocation. Official Mamba
checkpoints require CUDA; reference-backend fixtures support CPU verification.

```bash
python -m graphids detector calibrate \
  --system /path/to/detector-study/system.json \
  --system-sha256 EXPECTED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --cache-root /path/to/assessment-cache --device cuda \
  --output /new/path/calibrated

python -m graphids detector evaluate \
  --system /path/to/calibrated/system.json \
  --system-sha256 EXPECTED_CALIBRATED_SYSTEM_SHA256 \
  --roster /path/to/reviewed-assessment.json \
  --cache-root /path/to/assessment-cache --device cuda \
  --output /new/path/evaluated
```

Calibration only re-estimates thresholds for the previously selected allocation
and components, plus the frozen classifier/novelty comparators. It cannot select
new models or fit profiles. The new system binds its parent system and the entire
reviewed assessment roster; evaluation rejects a different roster. Alternatively,
evaluate the source-frozen system directly and report that threshold provenance.
Held-out-vehicle observations never calibrate thresholds or fit profiles.

The evaluator verifies approval before opening recordings or weights. It restores
checkpoint-owned normalizers and uses causal `stream` scoring directly, with
independent recording states and exact row coverage. It does not call the
validation-backed `test_dataloader`, fit a model, or adapt fitted buffers. The
existing historical evaluation protocol and evidence bundle remain unchanged.

The approved real evaluation roster remains empty. Passing implementation tests
does not establish detection improvement or independently calibrated error rates.
