# Independent-evaluation preparation — December 15, 2026

The user requested the next step toward paper results. This follow-up advances
CAN-MIRGU from a two-file format sample to complete original-capture ingestion
and a concrete endpoint/assessment proposal. It fits no model, computes no
target predictions and does not change the three locked transfer candidates.

External plans, raw/canonical traffic, frozen source and job logs are retained at:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/mirgu-assessment-prep-20261215T180659Z/
```

## Completed ingestion

The pre-download plan binds all 26 original injection and 12 benign logs in the
retained public author listing. Derived masquerade and suspension traces stay
outside this endpoint. Publisher-listed sizes total **5,661,056,525 bytes**, under
a 6 GiB cap. Download job **58408285** completed all 38 exact-size originals,
reusing the two previously hash-verified samples. It used two download workers;
public large-file confirmation forms were bounded and no account authentication
was attempted. These retained hashes identify bytes, not a publisher signature.

Strict ingestion job **58408309** passed **14 parser/metadata tests** before
freezing its implementation and reviewing the complete cohort with four CPU
workers. It published all 38 complete canonical CSVs, totaling 4,810,676,696
bytes. Every physical frame, equal timestamp, serialized payload length and
publisher binary label remains represented. No interval labels or clock repairs
were introduced. Malformed frames, clock regressions, mixed interfaces or a
positive label in a declared benign capture reject canonical publication.

| Population | Complete frames | Publisher positive labels |
| --- | ---: | ---: |
| Original benign captures | 106,479,422 | 0 |
| Original injection captures | 14,990,199 | 227,735 |
| Total | 121,469,621 | 227,735 |

There are **zero malformed-frame/clock defects**, 1,558,685 equal-timestamp rows
and zero adjacent duplicate physical frames. Whole-sequence physical/content
hashes and recorded clock spans find no exact full-sequence duplicates or span
overlaps. These bounded checks cannot rule out partial replay, clock-shifted
reuse or shared original sessions. They are not independence evidence by absence.
Payload lengths are verified against serialization; no separate wire DLC or
authenticated sender identity is claimed.

Recorded benign spans sum to 60,950.612199 seconds and injection-capture spans
to 7,756.804325 seconds. These are summed recording spans, not certified
independent driving hours. In particular, the `Day_1` folder contains timestamps
on both May 4 and May 5, 2023. Its first three files also have nearly contiguous
clock bounds. Folder membership cannot be used to count independent days or
to certify calibration/evaluation separation.

## Publisher metadata and endpoint proposal

The [author paper](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf)
specifies direct binary frame labels for injection data and window labels for
derived suspension. The latter are excluded. Its anonymized electric vehicle
does not establish a held-out make/model identity. The
[author repository](https://github.com/sampathrajapaksha/CAN-MIRGU) supplies the
public folder relationship used for the retained inventory.

The original 19,553-byte metadata text is unchanged. An explicit derivative
reader omits **37 trailing commas**, recording exact byte offsets, and retains
both `Multiple_attacks_2.injection_interval_5` occurrences in order. It does not
create a missing interval 6 or derive/relabel frames. Decimal number tokens stay
strings to avoid rounding original epoch timestamps. Three declared capture
durations differ from the measured spans by +1, +1 and −613 microseconds; these
discrepancies are preserved rather than repaired or used to adjust labels.

The pre-score proposal includes **37 main records**: 12 benign and 25 injection
captures. `Fuzzing_valid_IDs_DoS.log` is retained outside the main endpoint because
its publisher binary labels cannot separate its fuzzing and DoS frames. This
is an endpoint decision from publisher metadata before any predictions, not a
performance-based exclusion. One pure DoS capture remains for secondary metrics;
**24 non-DoS attack captures** are proposed. Mixed non-DoS captures retain coarse
mixed-family categories rather than invented per-window family annotations.

All proposed target records share one conservative corpus-level unit and have
`approved=false`, `prior_use_disclosed=false` and `untouched=false`. The proposal
does not certify that the unit is one real acquisition. Grouping conservatively
prevents these files being counted as independent observations. A frozen-threshold
assessment could be reviewed under this limitation once admission evidence is
available, with no acquisition interval because the locked minimum is five.
Independent normal calibration remains unavailable without documented session
separation. This proposal does not amend the original model or threshold locks.

The proposal retains the protocol's state reset at each published recording
boundary. A conservative acquisition group is the resampling/separation unit;
it does not join raw streams or assert that neighboring files are a single
continuous recording. Any later change to those stream boundaries must be
declared before scoring rather than chosen from target behavior.

## Prior-use review and remaining admission

Read-only metadata job **58408321** examined the retained shared MLflow database
(382 runs) and private development database (zero runs), searching names and
allowlisted data parameters for CAN-MIRGU references. It found none and read no
numeric model outcomes. This does not exclude other team members, unrecorded
inspection, external experiments or deleted artifacts. The user has been asked
for that project/team history; no response is inferred.

Before scoring, the missing human input is the earlier project/team use or
inspection history. Acquisition admission also needs review against the
unchanged protocol; the conservative one-unit proposal limits the possible
claim rather than manufacturing multiple independent sessions. No target
assessment or bootstrap is represented as complete. All original 83 checked-in
evidence artifacts remain preserved; the new compact bundle is separate.

`execution-plan.json` binds unsubmitted CPU-tree and GPU-neural assessment job
templates using the original study, three seed-42 models, frozen thresholds,
corpus axis and reviewed canonical files. Both use the existing readiness check;
the proposed roster remains unapproved and cannot execute assessment. No new
training or automatic threshold/weight adaptation is scheduled.

## Verification and exact next action

Final CPU job **58408395** completed with exit `0:0`. **284 CPU tests passed**,
47 were deselected, and Ruff, formatting, documentation lint, strict MkDocs and
all three Typst manuscript builds passed. The whole-corpus job's 14 parser
checks also passed before real ingestion. Final verification rehashed all **76
raw/canonical files**, preserved all **83 earlier evidence artifacts**, and
exported **14 new bundle artifacts**. All **97** local artifact hashes were
rechecked after export. The full paper remains 17 pages and now reports the
completed cohort review as preparation, not detection performance.

All four assessment mode/axis checks reject the proposed roster. The frozen
conditions report 37 pending admission/use dispositions; normal-calibrated
conditions also require independent normal calibration. No prepared scoring job
has been submitted and no model sees target traffic.

The next action is to obtain the earlier project/team CAN-MIRGU use/inspection
history and finish documented admission of the conservative frozen-condition
roster. If eligible, retain all three original locked models and run the prepared
CPU/GPU jobs once, reporting all target families and false positives. With one
conservative unit, the acquisition uncertainty result must remain insufficient
support; no independent-acquisition interval or normal-calibrated result follows.
Any later calibration split needs original-session evidence before its own
predeclared assessment. Additional source training does not resolve this input.

Subsequent clarification: the owner disclosed prior use of HCRL and
CAN-Train-and-Test, with no earlier CAN-MIRGU use. The separate
[frozen external-dataset assessment](2026-12-15-mirgu-frozen-assessment.md)
records this disclosure, bounded acquisition admission and the newly discovered
execution-capacity issue. This preparation's proposed roster and evidence bundle
remain their original unapproved snapshot.
