// Compile from bundled evidence; historical regeneration requires the archived workflow.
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
#let shared = ("graph_mamba", "gru", "histogram").map(name =>
  json("shared-comparison-evidence/" + name + ".json"))
#let repeats = json("publication-completion-evidence/repeats-summary.json")
#let pooled = json("publication-completion-evidence/pooled-summary.json")
#let target = json("mirgu-frozen-evidence/summary.json")
#let f(value) = str(calc.round(value, digits: 4))
#let pct(value) = str(calc.round(100 * value, digits: 4)) + "%"
#let pm(mean, sd) = [#f(mean) ± #f(sd)]
#let pm-count(mean, sd) = [#str(calc.round(mean, digits: 1)) ± #str(calc.round(sd, digits: 1))]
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
  Manuscript draft · Editorial revision 27 December 2026.
  This section accompanies `model-methodology.typ`. Results below are completed
  source-selection studies with their own frozen implementations and a separate
  frozen external-dataset assessment. Acquisition-level confirmation and EMA
  quality evidence remain pending.
]

#let results-body(variants: true) = [
= Models and scope of the evidence

The completed studies address objective sharing, graph context under the joint
objective and fixed ID novelty on a common source-validation cohort. The
methodology manuscript describes the stripped classifier core. A separate
December 11, 2026 pooled source comparison measures it against GRU and tree
controls. Its separate hash-bound reports supply the new table below; the
historical evidence bundle retains its original identities. A subsequent frozen
CAN-MIRGU assessment evaluates the three originally locked classifiers on a
separate external corpus, with explicit acquisition and execution limits.
The implementation/evidence table distinguishes that implementation
from the historical models used in the results below.

#if variants { include "model-variants.typ" }

= Shared classifier core, recurrent and tree controls

One model per method shares weights across the Impala and Silverado vehicles.
Both vehicles come from CTAT; this is a pooled two-vehicle, single-corpus source
comparison. Every method receives the same 51 causal frame fields without a
vehicle-identity feature. Timing profiles fit verified-normal training queries
only. Both neural models use width 128, two layers, dropout 0.1, ordinary BCE,
AdamW with learning rate 0.0001 and weight decay 0.01, and 100 epochs.
Histories reset per recording and detach between 16,384-frame chunks within
65,536-frame optimizer windows. Neural checkpoints use the earliest maximum
aggregate source-selection AP. The histogram classifier uses 100 fixed boosting
iterations without early stopping; its capacity-selection budget differs from
the neural epoch search. The following initial comparison uses seed 42.

#figure(
  tbl(table(
    columns: (1.15fr, 1fr, 1fr, 1fr, 1fr, 1fr), inset: 5pt,
    table.header([*Method*], [*Aggregate AP*], [*Non-DoS AP*], [*Non-DoS TP*],
      [*All-negative FP*], [*DoS TP*]),
    ..shared.map(r => (
      r.method, f(r.metrics.aggregate.frame_ap), f(r.metrics.non_dos.frame_ap),
      str(r.metrics.non_dos_operating_point.tp) + "/4606",
      str(r.metrics.aggregate_operating_point.fp),
      str(r.metrics.by_family.dos.operating_point.tp) + "/31878",
    )).flatten(),
  )),
  caption: [Reused source selection, one shared learned model per method.
    Each threshold permits the same 324 false positives among 3,248,139
    verified-normal frames. That budget does not constrain all-negative FP.],
  kind: table,
)

GraphIDS has the highest aggregate and non-DoS AP and the fewest all-negative
false positives. GRU detects 241 additional non-DoS positives and 40 additional
DoS positives with 5,247 additional false positives. Family results remain
mixed: GraphIDS and GRU each detect only 5/356 double-spoofing frames; random-ID
fuzzing detection is 1/172 for GraphIDS, 4/172 for GRU and 88/172 for the tree.
The graph therefore has no demonstrated universal family advantage. These
reused, single-seed measurements do not establish independent generalization,
graph-context benefit under BCE, or superiority across training seeds.
The separate matched repeat/control and completed pooled-training studies are
reported below. Our ingestion audit of the original HCRL files @song2020hcrl
finds 891,068 identical tail frames; HCRL selection captures are excluded from
the pooled study, which measures CTAT source selection only. ROAD remains excluded
from source fitting and unapproved for the locked transfer assessment.

== Matched BCE graph control across three seeds

The predeclared follow-up retains seeds 42, 43 and 44 for all four methods.
All 12 GraphIDS, graph-disabled GraphIDS, GRU and histogram fits have completed.
Every declared seed is included in the table. Both graph variants start from
identical parameter tensors and use the same inputs, BCE, optimizer, schedule
and checkpoint rule. Disabling graph context
leaves its allocated parameters present but unused. Each model still shares
weights across both CTAT vehicles.

#figure(
  tbl(table(
    columns: (1.35fr, 1fr, 1fr, 1fr), inset: 5pt,
    table.header([*Method*], [*Non-DoS AP*], [*Non-DoS TP*], [*All-negative FP*]),
    ..("graph_mamba", "graph_mamba_no_graph", "gru", "histogram").map(name => {
      let r = repeats.complete_method_summaries.at(name).endpoints
      (name, pm(r.non_dos_ap.mean, r.non_dos_ap.sample_sd),
        pm-count(r.non_dos_tp.mean, r.non_dos_tp.sample_sd),
        pm-count(r.all_negative_fp.mean, r.all_negative_fp.sample_sd))
    }).flatten(),
  )),
  caption: [Three-seed means and sample standard deviations on reused CTAT source
    selection. Counts use each fit's original source-normal threshold; the normal
    FP cap is shared, not the resulting all-negative FP count. These are descriptive
    optimizer statistics, not acquisition confidence intervals.],
  kind: table,
)

#let delta = repeats.paired_graph_differences.graph_mamba_no_graph.descriptive
GraphIDS minus the disabled control has mean non-DoS AP difference
#pm(delta.non_dos_ap.mean, delta.non_dos_ap.sample_sd), ranging from
#f(delta.non_dos_ap.minimum) to #f(delta.non_dos_ap.maximum).
The graph wins this ranking endpoint in two seeds. At the fixed operating rule,
its non-DoS TP differences are +225, −125 and −50; all-negative FP differences
are +741, −1,173 and +309. Triple-spoofing TP changes are +114, −177 and −64;
random-ID fuzzing changes are −2, −2 and 0. Aggregate AP is slightly lower on
average. Thus graph context does not provide consistent operating-point or
family retention benefits in these matched controls.

GRU has the highest mean non-DoS AP (0.6715) and detects a mean 3,921.7 non-DoS
positives, compared with GraphIDS's 3,606.0. It also produces a mean 9,445.3
all-negative false positives, compared with 4,333.0 for GraphIDS. The paired
GraphIDS-minus-GRU AP difference averages −0.0213 and changes sign across seeds.
The initial single-seed advantage therefore does not persist as a mean ranking
advantage in the repeat cohort. These descriptive means do not select a new
transfer candidate or support a statistical superiority claim.

The histogram's seed-43 threshold produces zero alerts, including zero DoS TP;
seed 44 detects only one DoS frame. Both results remain in the declared cohort.
Every saved metric is recomputed from selected scores and labels; replay from
all 12 completed checkpoints reproduces every float32 score and threshold
decision exactly. Exact timing-profile reconstruction uses each worker's original
training platform: one fallback float64 IQR differs by $1.11 times 10^(-16)$ across
CPU and GPU hosts. Aggregating the successful platform-specific workers preserves
the original exact-score rule; the initial failed cross-platform receipt is kept.
This verifies inference artifacts, not independent efficacy or a bitwise
cross-platform feature construction guarantee.
The new seed-42 GraphIDS fit differs from the original seed-42 trajectory
(non-DoS AP 0.7105 versus 0.7429); deterministic refitting has not been established.
The original is kept separate and is not a fourth repeat or a replacement winner.

=== Resource accounting

#figure(
  tbl(table(
    columns: (1.5fr, 1fr, 1.1fr), inset: 5pt,
    table.header([*Method*], [*Allocated neural parameters*], [*Mean run minutes*]),
    ..("graph_mamba", "graph_mamba_no_graph", "gru", "histogram").map(name => {
      let rows = repeats.runs.filter(r => r.method == name)
      let parameters = rows.first().neural_parameters
      (name, if parameters == none { [n/a] } else { str(parameters) },
        f(rows.map(r => r.runtime_seconds).sum() / rows.len() / 60))
    }).flatten(),
  )),
  caption: [Complete CTAT source runs, averaged over three seeds. Runtime includes
    fitting, repeated selection scoring, metrics and publication overhead; the
    tree runs on CPU and neural methods on GPU. These are experiment costs,
    not equal-hardware inference latency or embedded-device benchmarks.],
  kind: table,
)

The graph-disabled control retains allocated graph parameters even though the
disabled readout gives them no gradient. Its parameter count therefore describes
allocation rather than active capacity. GraphIDS and GRU also have unequal
parameter counts despite matched width/depth. The tree's fixed boosting count
differs from the 100-epoch neural checkpoint search. The original tree's isolated
fit-only history timer is invalid; this table uses the complete run timer.

== Pooled CTAT + HCRL source training

The separate seed-42 study trains each method on 17,624,485 source rows from
CTAT and original HCRL Car-Hacking normal/DoS/gear captures. Selection remains
the same 12,758,965 CTAT frames, including the same 4,606 non-DoS positives.
Pooled normal-training timing includes both corpora, while threshold calibration
has CTAT normal exposure only. HCRL contributes 9,097,784 training rows, including
the duplicated tail in both selected attack-training captures; those rows
represent 8,206,716 distinct HCRL physical-frame identities. This duplication
remains in ordinary unweighted training and is not treated as independent support.

#figure(
  tbl(table(
    columns: (1.4fr, 1fr, 1fr, 1fr, 1fr), inset: 5pt,
    table.header([*Method*], [*Non-DoS AP*], [*Non-DoS TP*],
      [*All-negative FP*], [*DoS TP*]),
    ..("graph_mamba", "graph_mamba_no_graph", "gru", "histogram").map(name => {
      let r = pooled.complete_method_summaries.at(name).endpoints
      (name, f(r.non_dos_ap.mean), str(int(r.non_dos_tp.mean)) + "/4606",
        str(int(r.all_negative_fp.mean)), str(int(r.dos_tp.mean)) + "/31878")
    }).flatten(),
  )),
  caption: [One seed, pooled CTAT + HCRL training and reused CTAT-only source
    selection. Each operating point uses the same CTAT-normal allowance of
    324 frames. No held-out HCRL or target-corpus measurement is present.],
  kind: table,
)

GraphIDS has higher non-DoS AP than GRU but detects 174 fewer non-DoS positives
with 25,336 fewer false positives. Disabling graph context reduces false positives
by 10,417 but also loses 158 non-DoS positives. The tree's strict threshold produces
zero alerts and remains in the reported cohort. All four selected checkpoints
reproduce exact saved scores and decisions, and the final metric audit includes
every declared method. This is a single-seed source study: it supplies neither
independent confirmation nor evidence that adding a corpus uniformly improves
performance. In particular, the initial CTAT-only GraphIDS fit has higher non-DoS
AP and fewer false positives than this pooled fit. Their different fitted
populations do not isolate a single causal explanation.

= Frozen external-dataset assessment

After the source model and endpoint locks, the project's prior-use disclosure
records earlier HCRL and CTAT use and no previous CAN-MIRGU use. We admit the original
CAN-MIRGU injection/benign cohort for a bounded external-dataset point
assessment @rajapaksha2024mirgu. The publisher describes collection on an
anonymous 2016 electric vehicle. This supplies a separate corpus from the
locked CTAT Impala/Silverado source, with unresolved session boundaries within
the target corpus. We conservatively group all targets into one union unit;
files and day folders are not counted as independent acquisitions. Pre-score
format/metadata inspection is disclosed and no untouched-cohort claim is made.

The roster contains #target.recordings published recordings and
#target.frames physical frames: 12 benign and 25 original injection captures.
The primary non-DoS endpoint includes 24 attack captures plus all benign traffic,
with #target.results.at(0).non_dos_positives positive frames. One pure DoS capture
is reported separately. The pre-score proposal excludes one mixed DoS/fuzzing
capture because its binary labels do not separate those families. All derived
suspension and masquerade traces remain outside the frame-origin endpoint.
The excluded original and its canonical form remain retained; exclusions do not
use predictions. State resets at each published recording boundary, as locked.

All three December 11 seed-42 checkpoints use their original source-trained
weights, timing statistics and source-normal thresholds. The later CTAT + HCRL
models are not substituted. There is no target fitting or calibration. A final
outcome-blind compatibility check finds 646 and 620 identifiers in two included
captures, exceeding the original 512-ID runtime rejection guard. Before scoring,
an explicit resource amendment raises only that guard to 1,024 IDs and the
graph-token guard from 8,388,608 to 16,777,216. The 16,384-frame chunks, learned
dimensions, attention arithmetic and retained states remain unchanged. This
preserves every identifier and frame. CPU checks and a real frozen source
checkpoint check on 65,536 frames give exact supported-input prediction equality.
The resource amendment is retained with the reviewed roster and worker protocols.

#figure(
  tbl(table(
    columns: (1.05fr, 0.8fr, 1fr, 1fr, 1fr, 0.85fr), inset: 5pt,
    table.header([*Method*], [*Non-DoS AP*], [*Non-DoS TP*], [*All-negative FP*],
      [*Normal FP*], [*Normal FPR*]),
    ..target.results.map(r => (
      (graph_mamba: [GraphIDS], gru: [GRU], histogram: [Histogram]).at(r.method),
      str(calc.round(r.non_dos_ap, digits: 6)), str(r.non_dos_tp), str(r.all_negative_fp),
      str(r.normal_fp), pct(r.normal_fpr),
    )).flatten(),
  )),
  caption: [Frozen source-threshold results on the complete 37-record CAN-MIRGU
    cohort. Non-DoS TP denominator is #target.results.at(0).non_dos_positives.
    Normal FP denominator is #target.normal_frames. All-negative FP includes
    negative frames inside attack recordings. No target-normal FP budget is
    imposed. Single seed; descriptive point estimates without acquisition CIs.],
  kind: table,
)

#figure(
  tbl(table(
    columns: (1.25fr, 1fr, 1fr, 1fr), inset: 4pt,
    table.header([*Family*], [*GraphIDS AP; TP/P*], [*GRU AP; TP/P*],
      [*Histogram AP; TP/P*]),
    ..target.by_family.keys().sorted().filter(k => k != "normal").map(k => (
      k.replace("_", " "),
      ..("graph_mamba", "gru", "histogram").map(m => {
        let r = target.by_family.at(k).at(m)
        [#f(r.frame_ap)#text("; ")#r.operating_point.tp/#r.positives]
      }),
    )).flatten(),
  )),
  caption: [Every admitted attack family at the same source thresholds. Family
    AP pools only that family's recording rows, including their negative frames;
    it is not the primary endpoint with the full benign cohort. DoS is secondary.
    Mixed non-DoS captures retain coarse publisher-metadata family categories.],
  kind: table,
)

The observed highest non-DoS AP is Histogram's 0.032108.
GraphIDS non-DoS AP is 0.001419, below the constant-score
AP baseline equal to the target positive prevalence. At the unchanged source
threshold it detects 40,145/215,596 non-DoS positives
(18.62%) while flagging 75.04% of benign frames.
This is poor frozen transfer in this evaluated condition. The source-normal
0.01% budget does not carry over to the target corpus. A threshold change would
not change score ranking or AP; no target threshold search is performed.
Observed method differences are descriptive, with no acquisition-level
significance conclusion. GRU detects 64,030 non-DoS positives
with 16,939,457 all-negative false positives, compared with
40,145 and 82,856,992 for GraphIDS. The source false-positive
advantage over GRU does not persist on this target.

The primary target positive prevalence is #pct(target.non_dos_prevalence),
corresponding to constant-score AP #str(calc.round(target.non_dos_prevalence, digits: 6)).
Different prevalence and attack composition limit direct interpretation of
absolute AP differences between source and target populations. Within the target
cohort, all methods use identical rows and labels.

The paired physical-row audit verifies identical 37-record coverage and original
model/timing/threshold identities for all methods. Its uncertainty disposition is
*insufficient acquisition support*: there is one conservative group, below the locked
minimum of five and the requirement of two per vehicle. No bootstrap interval or
statistical-superiority claim follows. The 106,479,422 benign frames span a summed
60,950.6 recorded seconds; these are not certified independent driving hours or
incident-alert exposure. Independent normal calibration and identifiable
make/model extrapolation remain unmeasured.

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

= Historical provenance reviews and locked assessment protocol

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
do not establish an untouched or independent cohort; the CTAT roster in that
review remains empty. These historical updates are retained separately in
`evaluation-review/`; the later CAN-MIRGU admission uses a distinct roster.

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

The current shared-model transfer protocol separately locks the original
GraphIDS, GRU and tree checkpoints, timing profiles and thresholds. It retains
source-frozen and separately normal-calibrated threshold modes, with two
predeclared paired non-DoS AP contrasts and acquisition-group bootstrap rules.
The later repeats and pooled fits do not replace those locked candidates.

ROAD passes the existing 28-capture ingestion review but provides injection
metadata rather than direct raw-frame sender labels @verma2024road. CAN-MIRGU
is a possible compatible injection cohort with publisher frame labels
@rajapaksha2024mirgu; its derived suspension-window labels are outside our
observed-frame origin endpoint. A subsequent complete review checks all 38
original injection/benign files: 121,469,621 frames, including 227,735 publisher
positive labels, with no malformed frames or clock regressions. Normal captures
contain 106,479,422 frames. Their recorded spans sum to 60,950.6 seconds; that sum
does not certify independent driving exposure. Original files and canonical
identities are retained without clock repair or interval-derived labels.

The proposal includes 12 benign and 25 injection captures; one mixed DoS/fuzzing
capture stays outside the main endpoint because it lacks per-frame family
labels. One pure DoS capture remains in secondary reporting, leaving 24 proposed
non-DoS attack captures. A metadata reader retains both duplicate interval-key
occurrences and records each omitted trailing comma in its derivative view;
publisher text and frame labels remain unchanged. The `Day_1` folder spans two
recorded calendar dates, so folder names cannot establish acquisition identity.
A conservative whole-corpus target unit avoids treating these files as
independent acquisitions, but cannot support the locked bootstrap or independent
normal-calibration splits. The owner subsequently disclosed prior HCRL/CTAT use and no earlier CAN-MIRGU
use. A separate admission retains this conservative group for the completed
frozen external-dataset assessment above, with prior ingestion inspection
disclosed. The older proposal remains its unapproved historical snapshot. ROAD
remains unapproved. Normal-calibrated evaluation and acquisition intervals remain
unmeasured rather than zero-valued results.

= Supported claims and remaining evidence

The historical source experiments support three bounded claims: classifier-only
supervision simplifies the active execution path and motivates a stability
comparison; causal graph context improves several selected macro measurements
under the historical joint objective across three seeds; and a fixed
vehicle-profiled ID rule complements weak source-cohort fuzzing detections.
They do not establish a uniformly superior detector, zero-shot novelty on new
vehicles, calibrated alerts per hour, or a measured EMA benefit. EMA
@moralesbrotons2024ema remains an implemented option for a separately justified
future fit. The GRU and tree comparisons now provide matched source baselines,
but differing checkpoint-search budgets, seed variability and the bounded
external result prevent a general claim that Mamba is preferable to simpler
temporal or pointwise models. GraphIDS has poor frozen transfer on the admitted
CAN-MIRGU cohort; the observed ranking does not establish statistical superiority
for any method without acquisition-level support. The BCE graph control also shows mixed effects,
which must remain distinct from the historical joint-objective result.

The frozen external-dataset point assessment is complete and reported separately
from source selection. The next empirical milestone is documented independent
acquisitions and a prospectively separate normal calibration/evaluation design.
Further model development using the now-observed target results would require
new selection and evaluation boundaries; this cohort must not silently become
an untouched confirmation set again. Additional component training does not
resolve acquisition uncertainty.

= Artifact reproduction

The historical numerical export was produced by job #evidence.slurm_job_id from
checkout #evidence.git_head.slice(0, 7). These identities and the later study and
assessment identities remain unchanged by this editorial revision.

The export hashes seven completed input reports, their linked source prediction
artifacts, reviewed inventory metadata, and selected historical checkpoints.
Its own source hashes and generated-artifact hashes accompany the tables.
Rounded values in this document are derived from the full-precision export;
learning curves were generated with Matplotlib. The checked-in evidence bundles
are sufficient to compile the manuscripts without fitting models, scoring
targets, or regenerating evidence. From the repository root:

```sh
typst compile docs/drafts/model-results.typ /path/to/output/model-results.pdf
typst compile docs/drafts/paper.typ /path/to/output/paper.pdf
```

The publication exporter is retired from the live checkout. Historical evidence
regeneration requires the complete archived runtime identified by
`archives/source-workflows-2026-12-16.json`, its matching dependencies, and the
completed lab inputs. From that restored archived source tree, inside a CPU Slurm
allocation, the consolidated publication entry point is:

```sh
python -m scripts.reports.publication \
  --evidence-root /path/to/experimentruns \
  --output /new/path/publication-evidence
```

This command belongs to the archived runtime; it is not a current `gx` command.
Review regenerated artifacts and their provenance before using a new bundle;
preserve the original reports, experiment identities, and evidence manifests.
`artifacts.json` binds the bundled JSON, SVG, and PDF artifacts to their hashes.
The historical export performs no neural fitting, target scoring, or candidate
approval. Source manifests retained in the evidence bundles describe the frozen
December manuscript versions; this editorial revision is separate from them.
The separate `mirgu-frozen-evidence` bundle retains all three completed target
reports, source-threshold worker protocols, admission/disclosure, execution
guards, real source equality check, full physical-row audit and the insufficient
acquisition-support disposition. Historical source/provenance bundles remain
unchanged. Its tables read full-precision verified target JSON; exporting that
bundle performs no further inference or endpoint selection.

]

#results-body()
#bibliography("model-methodology.bib", style: "ieee", title: "References")
