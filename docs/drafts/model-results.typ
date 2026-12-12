// Generate publication-evidence/ with scripts.event_publication_report, then:
// typst compile docs/drafts/model-results.typ docs/drafts/model-results.pdf
// All numerical tables are read from the hash-verified evidence export.
#set document(title: "Graph–Mamba: experimental evidence and evaluation protocol")
#set page(paper: "a4", margin: (x: 23mm, y: 22mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show table: set par(justify: false)
#show figure.caption: set par(justify: false)
#let evidence = json("publication-evidence/evidence.json")
#let protocol = json("publication-evidence/evaluation-protocol.json")
#let provenance = json("evaluation-review/review.json")
#let f(value) = str(calc.round(value, digits: 4))
#let pct(value) = str(calc.round(100 * value, digits: 4)) + "%"
#let pm(mean, sd) = [#f(mean) ± #f(sd)]
#let label(metric) = (
  aggregate_ap: "Aggregate AP",
  non_dos_ap: "Non-DoS AP",
  family_macro_ap: "Family macro AP",
  recording_macro_ap: "Recording macro AP",
  final_ap: "Final-epoch AP",
  last20_mean: "Final-20 mean AP",
).at(metric)
#let tbl(body) = text(size: 9pt, body)

#align(center)[
  #text(size: 18pt, weight: "bold")[Experimental evidence and evaluation protocol]
  #linebreak()
  #text(size: 12pt)[Message-preserving graph–Mamba for CAN intrusion detection]
]
#v(0.7em)
#text(size: 9pt)[
  Manuscript draft · Revised 4 December 2026.
  This section accompanies `model-methodology.typ`. Results below are completed
  source-selection studies with their own frozen implementations, not a held-out
  test of the new classifier core or EMA.
]

= Models and scope of the evidence

The completed studies address objective sharing, graph context under the joint
objective and fixed ID novelty on a common source-validation cohort. The
methodology manuscript describes the stripped classifier core. A separate
December 11, 2026 pooled source comparison now measures it against GRU and tree
controls; those results are outside this frozen historical evidence bundle.
The table distinguishes that implementation
from the historical models used in the results below.

#include "model-variants.typ"

= Experimental population and selection

Recordings derive from the can-train-and-test dataset family @lampe2024ctat.
The reviewed source cohort contains Impala and Silverado query recordings,
with training and validation roles fixed by the existing provenance-reviewed
manifest. The 100-epoch experiments expose 8,526,701 training frames per epoch
and 12,758,965 validation frames, including 36,484 attack-positive and 12,722,481
negative frames. The two verified-normal validation captures contain 3,248,139
frames and are the population used for the diagnostic false-positive budgets.
Negative frames within attack recordings remain a separate part of evaluation;
their false-positive behavior is not controlled by a budget fitted only on
verified-normal captures.

Each run selects its earliest maximum aggregate validation classification AP.
All subgroup measurements use that run's selected epoch; subgroup-specific
checkpoint selection is not performed. Final-epoch AP and the mean AP over
epochs 81–100 describe late training behavior separately from the selected
winner. AP is exact, noninterpolated frame AP with tied scores grouped at the
same rank endpoint. These repeated uses of source validation make the reported
values development evidence. The public test loader currently uses this same
validation role.

= Objective sharing and late training behavior

The seed-42 joint and classifier-only objective controls use the same initial
state identity, recording schedule, learning rate, training exposure, and
13,200 optimizer updates. They retain the historical full execution architecture;
the classifier-only objective assigns zero weight to payload prediction. The
structurally stripped classifier core has bounded equivalence checks and a later
separate source fit, but no matched historical training-equivalence result.
The source-selected epochs are
#evidence.objectives.at(0).selected_epoch for the joint objective and
#evidence.objectives.at(1).selected_epoch for the classifier-only objective.

#figure(
  tbl(table(
    columns: (1.8fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    inset: 5pt,
    table.header([*Objective*], [*Aggregate AP*], [*Non-DoS AP*],
      [*Family macro AP*], [*Recording macro AP*], [*Final AP*], [*Final-20 mean*]),
    ..evidence.objectives.map(r => (
      r.name, f(r.aggregate_ap), f(r.non_dos_ap), f(r.family_macro_ap),
      f(r.recording_macro_ap), f(r.final_ap), f(r.last20_mean),
    )).flatten(),
  )),
  caption: [Objective controls on reused source selection, seed 42. AP uses
    proportions on a 0–1 scale. Each row uses its own aggregate-AP winner.],
  kind: table,
)

Classifier-only training has higher selected aggregate AP and a higher
final-20 mean, while non-DoS, family-macro, and recording-macro AP are slightly
lower at its selected epoch. The comparison therefore supports a simplification
and stability motivation rather than an across-group accuracy improvement.
One seed does not establish a population-level effect.

#figure(
  image("publication-evidence/learning-curves.svg", width: 100%),
  caption: [Exact source-validation learning curves from the completed seed-42
    objective controls. The right panel expands the final 20 epochs and changes
    the vertical scale. Selecting a strong epoch does not imply stable learning.],
)

= Graph context under the historical joint objective

Matched graph-on and graph-disabled joint-objective runs are available for
seeds #evidence.graph.seeds.map(str).join(", "). The disabled control retains
the bus temporal encoder and historical payload predictor, replacing classifier
graph attention and gating with pointwise normalization. The table reports
arithmetic means and sample standard deviations over three seeds. These describe
optimizer variability on a common source cohort, not independent acquisitions
or confidence intervals for deployment performance.

#figure(
  tbl(table(
    columns: (1.5fr, 1.2fr, 1.2fr, 1.15fr),
    inset: 5pt,
    table.header([*Measurement*], [*Graph, mean ± SD*],
      [*No graph, mean ± SD*], [*Paired graph − no graph*]),
    ..("aggregate_ap", "non_dos_ap", "family_macro_ap", "recording_macro_ap",
      "final_ap", "last20_mean").map(metric => {
      let r = evidence.graph.metrics.at(metric)
      (label(metric), pm(r.graph_mean, r.graph_sample_sd),
        pm(r.no_graph_mean, r.no_graph_sample_sd), pm(r.delta_mean, r.delta_sample_sd))
    }).flatten(),
  )),
  caption: [Graph-context controls with payload weight one, seeds 42/43/44.
    Differences pair the same seed. Selected metrics use each run's own AP
    winner; final and late metrics use their named epochs.],
  kind: table,
)

Graph context improves selected non-DoS, family-macro, and recording-macro AP
in all three seed pairs. Removing graph context improves late stability.
The graph-on seed-44 final AP is
#f(evidence.graph_pairs.find(p => p.seed == 44).graph.final_ap), despite a
selected aggregate AP of
#f(evidence.graph_pairs.find(p => p.seed == 44).graph.aggregate_ap).
These results identify a tradeoff under the joint objective. They do not
establish graph benefit under BCE alone, Mamba-specific superiority, or
independent-vehicle generalization.

= Fixed ID novelty at a matched source-normal budget

The saved-score study fits a frozen set of normal-training IDs separately for
each source vehicle, following the unused-ID filtering motivation in FIDS
@lee2023fids. The rule abstains for vehicles without a profile. The neural
classifier and the classifier-OR-novelty decisions are compared at a total
budget of #pct(evidence.novelty.at(0).normal_budget.requested_fpr) on verified-normal
source-validation frames. Novelty's normal false positives are reserved before
selecting the neural threshold. These thresholds reuse selection data; they are
not independent operational calibration.

#figure(
  tbl(table(
    columns: (1.7fr, 1fr, 1fr, 0.9fr, 1fr),
    inset: 5pt,
    table.header([*Historical objective*], [*Fuzzing TP, classifier*],
      [*Fuzzing TP, OR*], [*Normal FP, OR*], [*All negative FP, OR*]),
    ..evidence.novelty.map(r => (
      r.name,
      str(r.fuzzing_decisions.classifier.tp) + "/" + str(r.fuzzing_decisions.classifier.positives),
      str(r.fuzzing_decisions.combined_at_budget.tp) + "/" + str(r.fuzzing_decisions.combined_at_budget.positives),
      str(r.normal_decisions.combined_at_budget.fp),
      str(r.all_frame_decisions.combined_at_budget.fp),
    )).flatten(),
  )),
  caption: [Fuzzing detection and explicit false-positive populations.
    Normal-FP denominator: 3,248,139 verified-normal selection frames.
    All-negative-FP denominator: 12,722,481 validation negatives, including
    negative frames in attack captures. Both comparators use seed 42.],
  kind: table,
)

The novelty rule alone detects 163 of 172 fuzzing frames. The OR decision
detects 164 because it can also retain known-ID attack detections from the
classifier. It adds zero false-positive frames on the reused validation cohort,
but this does not mean the combined detector has zero false positives. At these
thresholds, all-negative FPR is
#pct(evidence.novelty.at(0).all_frame_decisions.combined_at_budget.fpr) for the
joint model and
#pct(evidence.novelty.at(1).all_frame_decisions.combined_at_budget.fpr) for the
classifier-only objective, both above the source-normal selection budget.
The OR rule defines a binary decision, not a new calibrated probability or
neural AP improvement. The 172 fuzzing positives come from one validation
recording; independent novelty confirmation remains necessary.

= Evaluation readiness and prospective protocol

The inventory table below describes the frozen 2 December review. A separate
4 December provenance review supplies the subsequent identity corrections;
historical counts and publication evidence are preserved.

The metadata inventory contains
#evidence.evaluation_inventory.canonical_recordings canonical CTAT files.
Known reuse, alias, and exact-content links are closed transitively before
review dispositions are assigned. This audit reads saved inventory metadata
and completed source reports; it opens no raw candidate captures and computes
no target predictions.

#let inv = evidence.evaluation_inventory
#figure(
  tbl(table(
    columns: (3fr, 1fr),
    inset: 5pt,
    table.header([*Original inventory disposition*], [*Canonical files*]),
    [Source-used or connected by known reuse], str(inv.original_status_counts.source_used_or_reuse_connected),
    [Historically inspected or connected by known reuse], str(inv.original_status_counts.historically_inspected_or_reuse_connected),
    [Vehicle-identity review required], str(inv.original_status_counts.excluded_pending_vehicle_identity_review),
    [Provisional candidates before group closure and ingestion checks], str(inv.original_candidates),
    [Uninspected provisional normal candidates], str(inv.candidate_normal_recordings),
    [Approved independent evaluation recordings], str(inv.approved_recordings),
  )),
  caption: [Metadata status, not independent acquisition counts. Provisional
    candidates still require provenance and historical-inspection review.],
  kind: table,
)

All 16 canonical normal files have prior use or inspection. None remains an
uninspected provisional normal candidate. This does not prohibit a transparently
disclosed assessment on previously inspected normal data, but it prevents
describing such exposure as an untouched calibration or normal test set.
In that snapshot, group closure also propagates a known identity conflict to a provisional
interval-attack candidate that shares its reuse group. Missing overlap links
do not prove independent driving acquisitions.

Of the #inv.original_candidates original candidates, after group closure
#inv.candidate_dispositions.requires_provenance_and_inspection_review have no
recorded group-level ingestion or identity exclusion but still need provenance
and inspection review; #inv.candidate_dispositions.requires_ingestion_review
need ingestion review; and
#inv.candidate_dispositions.requires_identity_review needs identity review.
These dispositions propagate defects through known reuse groups rather than
judging each file in isolation.

The subsequent provenance review resolves
#provenance.counts.identity_conflicts_resolved canonical vehicle conflicts by
exact SHA256 matches to commit-pinned Traverse labeled files. The
#link("https://data.dtu.dk/articles/dataset/can-train-and-test/24805533/2")[publisher's version 2 description]
also distinguishes Silverado in `set_01/test_02` from Traverse in `set_01/test_04`.
The review records #provenance.counts.upstream_only_normal_leads additional
upstream normal-log leads outside the curated inventory. Their replay-base and
acquisition lineage remain unresolved. Read-only historical metadata also
establishes older evaluation activity across the CTAT datasets without complete
file-level attribution. Exact file identity and metadata availability therefore
do not establish an untouched or independent cohort; the approved roster remains
empty. These updates are retained separately in `evaluation-review/`.

The machine-readable `evaluation-readiness.json` lists every canonical file,
aliases, source digest, known reuse group, review disposition, and group-level
exclusion reasons. The accompanying `evaluation-protocol.json` fixes the
historical checkpoint identities and source diagnostic thresholds for a
prospective evaluation. Its approved roster is empty; protocol specification
does not manufacture a valid holdout.

The prospective primary endpoint is non-DoS frame AP on a provenance-reviewed
injection cohort, with aggregate, family, recording, and vehicle breakdowns.
The evaluation unit is the upstream acquisition/session together with all
derived attack variants and aliases. Model selection, timing fitting, calibration,
and evaluation must not split that unit. Parameters and checkpoint timing
buffers remain frozen; there is no target fitting or normalization adaptation.
Known-vehicle novelty uses only existing source-normal training profiles, and
abstains on unprofiled vehicles. Unknown-vehicle transfer is reported separately.
Suppression and masquerade remain separate stress cases; all-zero suppression
labels do not create verified-normal traffic.

Before scoring, the candidate roster needs commit-pinned upstream vehicle and
acquisition identity, resolved ingestion defects, and a historical-inspection
disclosure. Operational false-alarm claims need approved normal exposure with
actual counts and duration. If independent acquisitions support uncertainty
estimation, resampling must use those acquisitions or reuse groups rather than
individual correlated frames. New independent normal captures or a prospectively
collected cohort would address the clean-normal limitation directly.

= Supported claims and remaining evidence

The completed experiments support three bounded claims: classifier-only
supervision simplifies the active execution path and motivates a stability
comparison; causal graph context improves several selected macro measurements
under the historical joint objective across three seeds; and a fixed
vehicle-profiled ID rule complements weak source-cohort fuzzing detections.
They do not establish a uniformly superior detector, zero-shot novelty on new
vehicles, calibrated alerts per hour, or a measured EMA benefit. EMA
@moralesbrotons2024ema remains an implemented option for a separately justified
future fit. A claim that Mamba is preferable to simpler temporal or pointwise
models requires a matched baseline in addition to the existing graph controls.

The next empirical milestone is a provenance-reviewed evaluation roster and
one locked-checkpoint assessment with no target tuning. Until that roster is
valid, the paper should present these results as source-selection evidence and
the architecture as an implemented method. Additional component training does
not resolve the independence of the evaluation population.

= Artifact reproduction

The numerical export was produced by job #evidence.slurm_job_id from checkout
#evidence.git_head.slice(0, 7). These historical identities remain unchanged by
the 4 December editorial revision.

The export hashes seven completed input reports, their linked source prediction
artifacts, reviewed inventory metadata, and selected historical checkpoints.
Its own source hashes and generated-artifact hashes accompany the tables.
Rounded values in this document are derived from the full-precision export;
learning curves are generated with Matplotlib. To reproduce inside a CPU Slurm
allocation, provide the experiment-runs directory and a new output directory:

```sh
python -m scripts.event_publication_report \
  --evidence-root /path/to/experimentruns \
  --output /new/path/publication-evidence
```

Place the resulting `publication-evidence` directory beside this Typst source,
then compile with `typst compile model-results.typ model-results.pdf`.
`artifacts.json` binds generated JSON, SVG, and PDF artifacts to their hashes.
No neural fitting, target scoring, or candidate approval occurs during export.

#bibliography("model-methodology.bib", style: "ieee", title: "References")
