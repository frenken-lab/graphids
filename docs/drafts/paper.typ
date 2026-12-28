// Unified research draft; component manuscripts remain separately compilable.
// typst compile docs/drafts/paper.typ docs/drafts/paper.pdf
#import "model-methodology.typ": methodology-main, methodology-appendices
#import "model-results.typ": results-body, target
#set document(title: "GraphIDS: Message-preserving causal graph–Mamba for CAN intrusion detection")
#set page(paper: "a4", margin: (x: 23mm, y: 22mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show table: set par(justify: false)
#show figure.caption: set par(justify: false)

#align(center)[
  #text(size: 18pt, weight: "bold")[GraphIDS: Message-preserving causal graph–Mamba]
  #linebreak()
  #text(size: 13pt)[for frame-level CAN intrusion detection]
]
#v(0.6em)
#align(center, text(size: 9pt)[Research manuscript draft · Editorial revision 27 December 2026])
#v(0.7em)

#heading(numbering: none, outlined: false)[Abstract]
Frame-level intrusion detection on a Controller Area Network (CAN) requires
temporal context while preserving the observation and label of each message.
We present GraphIDS, a causal classifier that processes every frame in bus order
with a shared Mamba encoder and retrieves the latest earlier representation for
each CAN identifier through gated attention. Inputs contain raw payload,
identifier and timing fields; normalization is fitted only on verified-normal
source training. We compare the classifier with a causal GRU, boosted trees and
a matched graph-disabled control. On reused CTAT source selection, three-seed
GraphIDS non-DoS average precision is 0.6502 ± 0.0565, compared with
0.6177 ± 0.0010 without graph context and 0.6715 ± 0.0231 for GRU. GraphIDS
produces fewer mean false positives than GRU; its graph improves the matched
graph-disabled ranking endpoint in two seeds, while recall and attack-family
effects remain mixed. A separate CTAT + HCRL source-training study retains
CTAT-only selection after identifying 891,068 shared tail frames across HCRL
attack captures.
On a separately admitted CAN-MIRGU cohort of 121,028,289 frames, frozen
non-DoS AP is 0.001419 for GraphIDS, 0.002381 for GRU and
0.032108 for histogram trees. GraphIDS flags 75.04% of benign target
frames at its unchanged source threshold. These point results show poor frozen
GraphIDS transfer under the evaluated condition. Unresolved target sessions are
conservatively unioned, preventing acquisition confidence intervals or a separate
normal-calibrated assessment. We provide row-aligned evidence, checkpoint checks
and explicit provenance/resource limits; no deployment or universal
generalization claim follows.

= Introduction

CAN intrusion detection is shaped by both the representation of traffic and
the definition of the detection target. Public datasets include injected frames,
derived masquerade traces and attacks whose effects occur without an injected
message. Their annotations support different evaluation questions
@verma2024road. This work studies attacker-origin classification of observed
frames. Each prediction sees the current frame and its earlier bus history;
the method produces no prediction during complete bus silence.

A temporal encoder can summarize interleaved messages from many identifiers,
but its recurrent state does not expose a direct address for the latest
observation of a particular identifier. We investigate a combination of bus-order
temporal processing and explicit identifier-indexed memory. GraphIDS encodes
every frame using Mamba, then queries one stored earlier state per observed
identifier. The resulting attention readout augments classification. It is
written back only after scoring, preserving causal read-before-write behavior.
Temporal state, identifier memory and physical-time features play distinct roles.

Our empirical question is whether this explicit context helps when the inputs,
objective, source population and checkpoint rule are controlled. We compare
GraphIDS against a GRU and boosted trees, and disable graph context within the
same classifier for paired seed controls. We report non-DoS AP and thresholded
counts alongside aggregate AP because high DoS performance can conceal weak
performance on smaller attack families. A threshold budget fitted on normal-only
captures is accompanied by false positives across all negative selection frames.

The contributions are an implemented causal frame-preserving architecture;
matched source comparisons that expose both benefits and regressions; and an
auditable separation of source selection, numerical reproduction and a bounded
frozen external-dataset assessment. We make no priority claim for combining graph and
state-space models, and source-selected measurements do not establish superiority
on unseen acquisitions. The paper therefore reports a bounded source method study and a frozen
external-dataset assessment, including poor GraphIDS transfer and the acquisition
evidence still needed for stronger generalization claims.

= Related work

*Mamba-based CAN detection.* MambaCNN combines Mamba and convolutional
components with single-message and message-sequence detection stages
@feng2026mambacnn. The MIDS preprint models identifier and payload streams with
bidirectional Mamba for masquerade and tampering detection @liu2026mids.
These studies establish that using Mamba for CAN intrusion detection is already
explored. Our investigated design is a causal bus-order encoder followed by
explicit latest-ID memory retrieval, evaluated with matched graph-disabled
controls. We have not reproduced either published system on our frozen population,
so their reported scores are contextual evidence rather than comparative results.

*CAN graph models.* CGTS constructs CAN message graphs, applies a graph
Transformer and uses support vector data description for anomaly detection
@zhou2025cgts. Its graph construction uses a 100-message window and its endpoint
is graph-level anomaly detection. GraphIDS instead attaches a score to each
physical frame and retrieves preceding per-ID temporal states. These differences
in observation units and supervision mean that the published CGTS metrics are
not a matched baseline for our frame-origin endpoint. No claim of outperforming
CGTS follows from the present experiments.

*Temporal and memory models.* Mamba introduces input-dependent selective
state-space dynamics and a scan implementation for sequence modeling
@gu2023mamba. We use it as a bus-sequence encoder, retaining measured time as
input rather than replacing the learned selective step with elapsed seconds.
Temporal Graph Networks provide a general memory-based framework for timed
graph events @rossi2020tgn; our latest-ID replacement rule and post-encoder
attention are a specific design rather than a reproduction of that framework.
A GRU @cho2014gru supplies a simpler recurrent control on the same frame fields.
Equal width and depth do not imply equal parameter count or compute, which we
report separately.

*Rule-assisted detection.* FIDS combines a learned detector with sequence-hash
whitelisting and timing/identifier blacklisting to correct errors @lee2023fids.
Our historical novelty diagnostic uses a frozen per-vehicle normal-training ID
set and a simple OR decision; it does not implement the complete FIDS system.
The current shared-model comparison evaluates learned classifiers separately
from those historical novelty/timing compositions. An auxiliary rule's source
benefit cannot be attributed to the classifier architecture.

*Datasets and evaluation units.* CTAT supplies curated labeled CAN traces and
linked raw/replay artifacts @lampe2024ctat. A curated file split does not by
itself establish independent upstream acquisitions. ROAD provides raw captures
and injection metadata but does not directly label individual raw messages
@verma2024road. CAN-MIRGU provides real injection captures and derived attack
variants @rajapaksha2024mirgu. We admit its original injection/benign cohort for
a frozen point assessment after frame/provenance and prior-use review, retaining
unresolved target sessions in one conservative group. ROAD remains unapproved
for the raw-frame origin endpoint. Format compatibility alone does not certify
independent acquisitions.

= Method
#block[
  #set heading(offset: 1)
  #methodology-main()
]

= Experiments and results
#block[
  #set heading(offset: 1)
  #results-body(variants: false)
]

= Discussion and limitations

The current evidence supports a causal implementation and a measurable but
variable source effect of graph context. GRU has higher mean non-DoS AP and
recall than GraphIDS in the repeat cohort, while GraphIDS produces fewer mean
false positives. The three-seed results do not support
uniform improvements in attack-family recall or operating-point false positives.
The initial single-seed GraphIDS comparison is stronger than its newly declared
repeat cohort, and those cohorts remain separate. Checkpoint inference
reproduction does not establish deterministic refitting or remove source-selection
bias. Three optimizer seeds measure fitting variability on one population rather
than uncertainty across independent driving acquisitions.

Adding HCRL source traffic changes training exposure, vehicle mix and timing
profiles simultaneously. The pooled experiment contains one seed and evaluates
only CTAT source selection. It therefore neither isolates a mechanism for
cross-corpus improvement nor measures held-out HCRL accuracy. Shared HCRL tail
frames further show why row counts cannot be treated as acquisition counts.

The frame-origin endpoint also limits operational interpretation. Unknown labels
are excluded from metrics, suppression during silence has no observed positive
frame, and an alert count does not define incident recall or latency. A normal-only
false-positive budget does not constrain negative frames inside attack recordings,
and frame false positives cannot be converted directly to alerts per hour without
an incident aggregation rule and approved normal exposure. No embedded-device
real-time or deployment claim is made from GPU source experiments.

The frozen CAN-MIRGU assessment exposes a transfer failure for GraphIDS at the
source operating point. The original model weights, timing profiles and
thresholds remain fixed, with a disclosed pre-score increase to two execution
rejection guards so every identifier and frame is retained. Source-checkpoint
predictions remain exactly equal under that resource amendment. This result
does not isolate the cause of failure: vehicle, traffic composition, attack
mechanisms and prevalence differ together. A new threshold would not change
the poor score-ranking endpoint.

Acquisition-level uncertainty remains unresolved. The paired audit verifies
physical-row identity across models, but one conservative target group cannot
support the locked confidence intervals. Exact original sessions and independent
normal calibration/evaluation exposure remain unavailable. The target has now
been evaluated; future development from its outcomes must disclose that use
and define new assessment boundaries. No real target confidence interval or
statistical-superiority conclusion is reported.

= Conclusion

GraphIDS combines chronological Mamba processing with causal retrieval of the
latest earlier state per CAN identifier while preserving frame-level predictions.
Completed source studies show that its graph context can improve non-DoS ranking,
but the effect varies across seeds and does not guarantee better recall or fewer
false positives. The completed frozen CAN-MIRGU assessment shows poor GraphIDS
transfer at its source threshold and does not support a general superiority
claim. The pooled training study supplies separate development evidence.
Documented independent acquisitions and prospectively separated normal
calibration/evaluation remain necessary for stronger deployment conclusions.

#pagebreak()
#set heading(numbering: none)
#methodology-appendices()
#bibliography("model-methodology.bib", style: "ieee", title: "References")
