# Family and recording retention — December 5, 2026

The new [retention comparison](../reference/independent-detection.md#family-and-recording-retention)
checks whether aggregate source gains coexist with every attack family's original
TP count. It joins the original source grid and adaptive timing refinement by
exact report/system identities. [Hash-bound pointers](2026-12-05-detector-retention.json)
identify the output and test receipt.

## Result

Across **36 unique feasible policies** at the primary 0.01% verified-normal frame
budget, **only the original selected policy** retains every family's TP count.
It is also the only policy retaining every recording's TP count. Therefore none
of the tested alternatives is a retaining improvement in non-DoS TP and
all-negative FP relative to the original selection. This conclusion concerns the
tested frozen candidates on reused source data; it does not rule out other
compositions or establish independent performance.

The conservative parallel candidate has 4,223 rather than 4,057 non-DoS TP and
7,045 rather than 8,227 all-negative FP. Its aggregate advantage coexists with
these changes relative to the original selection:

| Family | Original TP | Parallel TP | TP change | FP change |
| --- | ---: | ---: | ---: | ---: |
| Double spoofing | 177 | 354 | +177 | −201 |
| Triple spoofing | 781 | 805 | +24 | +70 |
| RPM spoofing | 213 | 181 | −32 | −12 |
| Gear spoofing | 505 | 503 | −2 | −206 |
| Random-ID fuzzing | 166 | 165 | −1 | +532 |
| Standstill | 2,215 | 2,215 | 0 | 0 |
| DoS | 31,867 | 31,867 | 0 | −1,386 |

The two lost gear detections are both Silverado force-neutral frames; Impala
force-neutral remains 492/492. The recording losses are Impala RPM (32), Silverado
force-neutral (2) and Silverado fuzzing (1). Verified-normal FP increase by 21,
from 303 to 324, within the unchanged 324-frame allowance. Equal TP counts do not
imply identical detected frames. Negative frames in attack captures retain their
original labels.

## Implemented checks and verification

`graphids/detection_diagnostics.py` computes family/recording count deltas and
frontiers separately. `scripts/event_detection_retention.py` reads saved report
summaries only. It verifies input hashes, source-only stage, exact refinement
lineage, repeated policy/count agreement, identical group populations, complete
group partitions and a shared normal-frame budget. It publishes JSON, Markdown
and an artifact manifest in a new directory. It adopts no acceptance criterion,
selects no winner and changes no exported system or thresholds.

CPU Slurm job **17616513** passes **227 tests**, with 44 GPU/Slurm tests deselected,
then successfully runs the real report comparison. New cases cover a family gain
that hides a vehicle loss, DoS retention, changed cohorts/groups/budgets,
inconsistent group totals, duplicate references, hash corruption and rejection
of assessment systems. The source report/system, refinement report, candidate
bundle and 19 publication/provenance artifacts remain hash-identical. No neural
fit or target recording access occurred.

## Next experiment and publication work

Keep the original selected classifier, novelty and gap decisions, and OR only
the existing missing-ID timing branch. Freeze this source-only composition
before replay; reuse the existing branch threshold without a search. Check that
every original alert survives, then measure added TP/FP by recording and family
and reproduce the verified-normal budget. This directly tests timing-coverage
gains while preserving the original detections. It may add all-negative FP and
does not bypass the need for an explicit acceptance cap. The existing schema-2
bundle/calibration contract is for the conservative zero-allocation composition;
exporting this proposed variant would require a separately specified contract.

After that bounded composition check, investigate causal payload context for
supported-ID misses rather than extending timing coverage again. Record the
experiment and normal-only fitting/calibration rules before inspecting its
source results; avoid attack-ID-specific thresholds or an expanding label-driven
grid. Keep the acquisition/provenance review in parallel: zero recordings are
currently approved for independent evaluation, and additional source experiments
cannot resolve that publication blocker.

Receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/detector-retention-20261205T233626Z/`.
