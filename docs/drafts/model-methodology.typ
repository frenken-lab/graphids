// Compile from the repository root:
// typst compile docs/drafts/model-methodology.typ docs/drafts/model-methodology.pdf
// Implementation basis: bd0ba66784d8f43c3a7dbd9030ff9edf33cac687.
// The PDF is generated and intentionally follows the repository's *.pdf ignore.
#set document(title: "Methodology: Message-preserving graph–Mamba for CAN intrusion detection")
#set page(paper: "a4", margin: (x: 23mm, y: 22mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show table: set par(justify: false)
#show figure.caption: set par(justify: false)
#let cat = math.op("concat")
#let ln = math.op("LN")
#let sg = math.op("sigmoid")
#let ind = math.op("𝟙")

#align(center)[
  #text(size: 18pt, weight: "bold")[Message-preserving graph–Mamba]
  #linebreak()
  #text(size: 13pt)[Methodology for frame-level CAN intrusion detection]
]
#v(0.7em)
#text(size: 9pt)[
  Manuscript draft · Editorial revision 27 December 2026 · Historical implementation basis
  #link("https://github.com/frenken-lab/graphids/tree/bd0ba66784d8f43c3a7dbd9030ff9edf33cac687")[`bd0ba66`].
  The main method describes the classifier core. Historical objective controls
  and current-core source comparisons are distinguished in the evidence table.
]

#let methodology-main() = [
= Method overview and evidence

Each CAN frame becomes a vector of payload, identifier and timing features.
A shared Mamba encoder processes those vectors in bus order. The current
representation queries the latest earlier representation for each observed CAN
ID, and a gated attention readout supplies context to a frame classifier.
Every observed frame is preserved. The prediction target is attacker origin;
frame scores alone do not define incident detection or detection during silence.

#figure(
  align(center, stack(
    dir: ttb, spacing: 4pt,
    block(width: 100%, inset: 7pt, stroke: 0.5pt)[
      *Current frame:* payload, CAN ID, length and timing → 51 fields
    ],
    [↓],
    block(width: 100%, inset: 7pt, stroke: 0.5pt)[
      *Temporal encoding:* projection → two Mamba blocks → current state $h_i$
    ],
    [↓],
    block(width: 100%, inset: 7pt, stroke: 0.5pt)[
      *Relational readout:* $h_i$ attends to latest *earlier* state per CAN ID
    ],
    [↓],
    block(width: 100%, inset: 7pt, stroke: 0.5pt)[
      *Classification:* gated residual + normalization → linear head → $p_i$
    ],
    [After scoring: replace the current ID's memory with $h_i$.],
  )),
  caption: [Classifier-core architecture. Mamba carries bus-sequence state;
    graph memory provides explicit ID-indexed access. Graph output does not
    feed back into Mamba. Histories are independent between recordings.],
) <architecture>

#include "model-variants.typ"

The stripped core is the current implementation baseline. Completed studies
compare it with a GRU, boosted trees and a graph-disabled core, including three
optimizer seeds on CTAT and a separate single-seed CTAT + HCRL training study.
The companion results manuscript distinguishes these from the frozen historical
training controls. Source-selected measurements and the later bounded frozen
CAN-MIRGU external-dataset assessment are reported separately.
Optional parameter averaging and ID novelty are specified in the appendices.

= Problem formulation and observation protocol

Let a recording contain the ordered CAN frame sequence
$cal(E) = (e_1, dots, e_T)$, with
$e_i = (t_i, a_i, ell_i, b_i)$: physical timestamp $t_i$, arbitration
identifier $a_i in {0, dots, 2^29 - 1}$, observed payload length
$ell_i in {0, dots, 8}$, and up to eight byte values $b_i$.
The frame label $y_i in {0, 1, -1}$ denotes normal, attacker-origin,
or unknown supervision, respectively. Given the observed prefix, the model
produces $p_i = f_(theta)(e_1, dots, e_i)$, a sigmoid classifier score for
attacker origin. The current frame, including its payload, is available for
classification. Later frames are unavailable to its prediction.

Physical row order defines the sequence, including the order of equal-timestamp
frames. Ingestion preserves duplicates, all available identifier bits, payload
bytes, lengths, and double-precision timestamps. Reviewed upstream clock repairs
are accepted as provenance; ingestion rejects decreasing timestamps rather than
silently sorting observations. No unavailable wire flags or decoded vehicle
signals are reconstructed. Every observed frame is encoded and scored once;
there is no time-bin selection, representative-message replacement, or
message-count aggregation before encoding.

Recordings derive from the can-train-and-test dataset family and its linked
CAN logs @lampe2024ctat. Our reviewed manifest, rather than folder names alone,
defines the experimental roles. Reviewed source recordings have explicit training-query and validation-query
roles. Reserved reference recordings do not supply query training examples, and
target recordings are excluded before their files are opened. Supervised
training uses all known labels in training queries. Timing statistics use only
independently verified-normal training queries. Validation recordings provide
model selection and the explicitly described diagnostic thresholds. Recording
names, roles, source interfaces, normality flags, and labels are excluded from
learned features. The current source preset selects the reviewed Impala and
Silverado cohort; the split manifest and source hashes identify the exact
population. The protocol does not itself constitute held-out-vehicle evaluation.

= Frame representation and training-fitted timing

Let $m_(i,j) = ind[j < ell_i]$ for zero-indexed byte positions
$j in {0, dots, 7}$. Missing byte positions are zero padded and accompanied
by their presence masks. Define elapsed recording time
$tau_i = t_i - t_1$ and bus interarrival time
$delta_i = t_i - t_(i-1)$, with $delta_1 = 0$.
For the current ID, let
$pi_i = max {k < i : a_k = a_i}$ when a predecessor exists, and
$s_i = ind[pi_i " exists"]$.
The same-ID gap is $g_i = t_i - t_(pi_i)$ if $s_i = 1$ and zero otherwise.
Predecessors are defined over the entire recording prefix, including across
execution-chunk boundaries.

The preceding same-ID gap is normalized using frozen statistics fitted only
on verified-normal training traffic. Let $tilde(g)_i$ be that normalized gap
and $u_i$ indicate a supported ID table and an observed predecessor. On first
occurrence, $(tilde(g)_i, u_i, 1-s_i) = (0, 0, 1)$. The default pools training
statistics across source vehicles. Appendix A specifies sampling, clipping and
fallback rules; evaluation never refits these tables.

#block(breakable: false)[
  The complete model input has 51 scalar fields:

  $ x_i = cat(b_i / 255, m_i, "bits"_(29)(a_i), ell_i / 8,
    tau_i, delta_i, tilde(g)_i, u_i, 1 - s_i) in RR^51. $ <input>
]

Identifier bits are ordered from least to most significant. Elapsed and
interarrival times remain raw seconds; they are computed in double precision
and converted to model precision at projection. The timing tables are fitted
once, stored as checkpoint buffers, and reused unchanged during evaluation.
Evaluation traffic never updates them. A separate experimental variant fits
vehicle-local timing tables and uses explicit vehicle metadata only to select
statistics; it is not the default method described here.

= Shared temporal encoder

== Event order and physical time

Temporal processing uses one recurrent step per observed bus frame. The
sequence index $i$ therefore measures event order, while $tau_i$, $delta_i$,
and $tilde(g)_i$ describe physical time at recording, bus, and same-ID scales.
Irregular arrivals are retained without resampling. Equal-timestamp frames still
advance the recurrence in their physical row order. A long gap is represented
when the next frame arrives; the model does not insert intermediate clock ticks
or autonomously update its state during silence.

The shared bus sequence exposes cross-ID ordering to the temporal encoder.
For example, a frame from ID $a$ can influence the temporal representation of
the next frame from ID $b$, even before graph attention is applied. Same-ID
timing features add recurrence information for the current ID without splitting
the bus into separate time series. The graph subsequently retrieves ID-indexed
states from this already contextualized bus representation.

== Temporal encoding and selective memory

An affine projection maps each observation to width $d = 128$:
$h_i^((0)) = W_("in") x_i + b_("in")$.
Two pre-normalized residual Mamba-1 blocks process the chronological bus
sequence, sharing parameters across all CAN IDs:

$ h_i^((l)) = h_i^((l-1)) + "Dropout"(
  "Mamba"_(l)(ln_(l)(h_i^((l-1))))), quad l = 1, 2. $ <temporal>

Mamba-1 @gu2023mamba combines a causal convolution with a selective state-space
recurrence. Its input-dependent write, read and retention operations let incoming
content influence what enters and survives in finite memory. This does not
ensure that every past frame remains recoverable. Each block uses expansion two,
16 state coordinates per inner channel and convolution width four. Residual
dropout is 0.1; the final temporal representation is $h_i = h_i^((2))$.

The learned selective step $Delta_i$ is distinct from the measured bus gap
$delta_i$. Physical timing can influence dynamics through features; elapsed
seconds are not substituted into the transition. Appendix B gives the exact
recurrence and carried-state correction.

Each recording carries both convolution and state-space caches across execution
chunks and CAN-ID changes. Chunk boundaries change gradient storage rather than
the observed sequence.

== History horizon, gradient horizon, and relational context

The 16,384-event chunk length bounds the training gradient horizon; it is not
a hard limit on the available observation history. Numerical state carries
information from earlier chunks while gradients stop at each boundary. The
65,536-event optimizer window accumulates several such truncated gradients;
it does not create a single 65,536-event differentiable sequence. During
evaluation, state is carried through the complete recording without gradient
construction. Separate recordings never share histories.

For fixed layer dimensions, temporal scan work grows linearly with the number
of frames and recurrent cache size does not grow with recording length. This
motivates Mamba for long recordings, while leaving empirical accuracy and
throughput to measurement. Temporal memory and graph memory serve different
roles: the selective state compresses the ordered bus prefix, whereas the graph
retains one explicitly addressable latest state per observed ID. The graph does
not feed its readout back into the Mamba recurrence; it augments classification
after temporal encoding. Both paths remain causal with respect to physical row
order.

= Causal CAN-ID graph readout

The graph stores one vector per observed CAN ID: its latest earlier Mamba
output. Classification reads that memory before replacing the current ID entry.
The example below shows the read/write ordering.

#figure(
  text(size: 9pt, table(
    columns: (0.7fr, 1.7fr, 1.7fr), inset: 5pt,
    table.header([*Frame*], [*Memory read before scoring*], [*Memory after scoring*]),
    [$A_1$], [Empty; zero aggregate], [$A: h_1$],
    [$B_1$], [$A: h_1$], [$A: h_1$, $B: h_2$],
    [$A_2$], [$A: h_1$, $B: h_2$], [$A: h_3$, $B: h_2$],
  )),
  caption: [Three frames with IDs A, B, A. Mamba processes all three in bus order;
    its outputs are $h_1$, $h_2$, $h_3$. The current state is written to graph
    memory only after its prediction is defined.],
  kind: table,
)

Before scoring frame $i$, define the preceding-ID set
$cal(A)_i = {a_k : k < i}$ and

$ M_(i)(a) = h_(max {k < i : a_k = a}), quad a in cal(A)_i. $ <memory>

Thus, each node stores the latest preceding *bus-contextual temporal state*
for that ID. The node is not an average of its messages and has no separate
learned recurrent update. Memory-based processing of timed graphs has precedent
in Temporal Graph Networks @rossi2020tgn; the latest-state replacement rule here
is a project-specific design, rather than an implementation of their full
architecture.

#block(breakable: false)[
  Using affine query, key, and value maps, compute
  $q_i = Q(h_i)$, $k_(i,a) = K(M_(i)(a))$, and
  $v_(i,a) = V(M_(i)(a))$. A single scaled dot-product attention readout
  @vaswani2017attention gives

  $ alpha_(i,a) = exp(q_i^T k_(i,a) / sqrt(d)) /
    (sum_(b in cal(A)_i) exp(q_i^T k_(i,b) / sqrt(d))), $ <attention>
  $ r_i = sum_(a in cal(A)_i) alpha_(i,a) v_(i,a). $ <aggregate>
]

Set $r_i = 0$ for empty history. Future IDs and current/future states receive
zero attention mass. A learned elementwise gate integrates this context:

$ gamma_i = sg(W_g cat(h_i, r_i) + b_g), $ <gate>
$ z_i = ln_(g)(h_i + gamma_i ⊙ r_i), quad
  l_i = w_c^T z_i + b_c, quad p_i = sg(l_i). $ <classifier>

Only after the prediction is defined is the node for $a_i$ replaced by $h_i$.
Other nodes retain their latest states. This ordering also excludes the current
frame from its own graph memory. The graph expresses learned attention from the
current event to all preceding ID nodes; no correlation-selected adjacency,
fixed neighborhood, or iterative graph-convolution stack is supplied.

With $N$ encountered IDs, graph attention requires $O(N d)$ work per event
after projection and $O(N d)$ persistent node memory. Attention is tiled to bound
temporary workspace. Node capacity is 512 in the preset; exceeding capacity or
graph-work limits raises an error instead of evicting IDs or dropping frames.
Linear-time temporal encoding alone therefore does not establish constant graph
cost as the number of distinct IDs grows. The graph-disabled component control
uses $z_i = ln_(g)(h_i)$ with the same classifier.

= Supervision and chronological optimization

The classifier core is trained with ordinary, unweighted binary cross-entropy.
For the known-label frames $cal(K)_w$ in optimizer window $w$,

$ cal(L)_w = -1 / abs(cal(K)_w) sum_(i in cal(K)_w)
  (y_i log(p_i) + (1-y_i) log(1-p_i)). $ <bce>

The implementation evaluates this expression stably from logits. Unknown-label
frames still advance the temporal and graph histories but contribute no
supervised loss. A window without active targets is traversed without an
optimizer or EMA update.

The recording schedule processes each recording chronologically, using
16,384-event chunks and optimizer windows of up to 65,536 events. Short tails
are retained without padding, replay, or dropped scored rows. Each chunk's loss
sum is divided by the complete window's known-label count before backward;
the final partial window uses its actual eligible count. Gradients accumulate
across these chunks before a single optimizer update. Hidden states are carried
as numerical values but detached at every chunk boundary, giving truncated
backpropagation through time. They also persist across optimizer updates without
prefix replay or re-encoding. All histories reset at recording boundaries and
at the beginning of a new training epoch.

Optimization uses AdamW @loshchilov2019adamw with constant learning rate
$10^(-4)$, weight decay 0.01, default moment coefficients $(0.9, 0.999)$,
and numerical epsilon $10^(-8)$. The global gradient norm is clipped to one
before each update. The current classifier-core preset specifies 100 epochs,
seed 42, one active recording stream, one GPU, and FP32 arithmetic. It does not
use automatic mixed precision or a learning-rate scheduler. These are the
specified reproduction settings; they do not imply that a fresh fit of every
implemented variant has been completed.

= Evaluation and reproducibility

Evaluation starts each recording with empty chronological state and computes a
score for every physical frame. Unknown labels are retained in coverage but
excluded from supervised metrics. Checkpoints are selected by the earliest
maximum aggregate source-validation classification average precision (AP).
AP is computed exactly on all known-label frames, grouping equal scores at the
same rank endpoint, without histogram approximation or interpolation.
Recording-macro AP averages mixed-class recordings; single-class groups have
undefined AP. Reports also retain recording, attack-family, non-DoS, and normal
exposure breakdowns. The novelty study reports incremental TP/FP, overlaps,
support, and matched-budget recall. Counts refer to individual frames, not
merged alerts or alerts per hour.

All predictions are aligned to recording/source identities, physical rows,
timestamps, IDs, and labels. In the Lightning experiment path, exact coverage is
required before an epoch is published. Lightning checkpoints include fitted
timing buffers, source/configuration identity, and Python, NumPy, PyTorch, and
CUDA RNG states. That path supports resume at complete epoch boundaries;
incompatible configurations and incomplete coverage are rejected. Live and
averaged variants retain separate selected/latest scores.

The matched GraphIDS/GRU/tree studies use a separate comparison loop. Neural
`best.pt` files retain selected weights and method, seed, epoch, and source
identity; `latest.pt` retains weights, optimizer state, and epoch. Frozen timing
profiles are also saved in `timing.npz`. The study artifacts bind selected
weights, timing profiles, and row-aligned scores for inference replay. The
comparison loop does not save the full RNG/resume contract or expose Lightning's
epoch-boundary resume interface. Exact checkpoint inference replay and exact
training continuation are therefore separate claims.

#block(breakable: false)[
  The current public test loader uses the same source-validation role; it is not
  an independent test split. Consequently, these selection metrics and diagnostic
  thresholds support source-cohort analysis, with independent vehicle or capture
  generalization requiring a separately frozen evaluation protocol. An
  observed-frame detector also produces no score during complete bus silence;
  suppression or missing-arrival detection is outside this prediction unit.
]

]

#let methodology-appendices() = [
= Appendix A. Fitted timing tables

For each supported numeric ID, a frozen timing table is fitted to sampled
same-ID predecessor gaps from verified-normal training queries. Deterministic,
evenly spaced sampling retains at most 65,536 candidate rows per recording;
only rows with a same-ID predecessor contribute to that gap table. An ID needs
at least 32 sampled pairs for its own table. Other IDs use the pooled
same-ID-gap table. If no same-ID training pairs exist, the pooled fallback is
fitted from training bus gaps. The default pools statistics across the reviewed
source vehicles; it does not assert that equal IDs have equal semantics.

For a gap sample set $G$, let $c$ be its median strictly positive gap
(or one second if none is positive), and let
$q = max(Q_(0.999)(G), c)$.
Compute $v(g) = log(1 + min(g, q) / c)$, then fit
$mu = Q_(0.5)(v(G))$ and $r = Q_(0.75)(v(G)) - Q_(0.25)(v(G))$.
Use $r = 1$ when the fitted spread is below $10^(-6)$.
The transformed timing feature is

$ tilde(g)_i = s_i (log(1 + min(g_i, q) / c) - mu) / r. $ <gap>

The support indicator $u_i$ is one only if the current ID has its own fitted
table and a predecessor has been observed. First occurrences have
$(tilde(g)_i, u_i, 1-s_i) = (0, 0, 1)$.

= Appendix B. Mamba recurrence and chunk execution

The selective state-space mechanism follows Gu and Dao @gu2023mamba.
Within each block, the normalized input is linearly projected into two
256-channel branches. The first branch passes through a learned causal
depthwise convolution of width four and SiLU activation, combining the current
projected input with its three preceding projected inputs. The second branch
supplies the output gate. This separates local sequence mixing from the
carried selective state. Layer indices are omitted below for clarity.

Let $v_(i,c)$ be the activated causal-convolution
output for inner channel $c$, $z_(i,c)$ its gate input, and
$S_(i,c,n)$ the recurrent state for state coordinate $n$.
The input-dependent step $Delta_(i,c)$ is positive, and the diagonal
transition parameter is $A_(c,n) < 0$. The implemented recurrence is

$ S_(i,c,n) = exp(Delta_(i,c) A_(c,n)) S_(i-1,c,n)
  + Delta_(i,c) B_(i,n) v_(i,c), $ <ssm>
$ o_(i,c) = (sum_(n=1)^16 C_(i,n) S_(i,c,n) + D_c v_(i,c))
  "SiLU"(z_(i,c)). $ <ssm-output>

The vectors $B_i$, $C_i$, and $Delta_i$ depend on the convolved input;
an output projection maps $o_i$ back to width $d$. The learned selective step
$Delta_i$ is produced by a low-rank input projection followed by a
channel-wise affine map and softplus. The transition is parameterized as
$A_(c,n) = -exp(Lambda_(c,n))$.
Consequently, $exp(Delta_(i,c) A_(c,n))$ determines how much previous
state survives, $Delta_(i,c) B_(i,n) v_(i,c)$ writes new information,
and $C_(i,n)$ controls its readout. Selectivity means these write, read,
and retention operations depend on the incoming content. It does not guarantee
that every past frame remains recoverable from the finite state.

The selective step $Delta_i$ is distinct from the measured bus gap $delta_i$:
the implementation does not substitute elapsed seconds into the state transition.
Physical timing can influence the learned dynamics through the observation
features, but the model is an event-driven sequence model rather than a
continuous-time state evolution with prescribed wall-clock decay.
Each block uses expansion factor two, 16 state coordinates per inner channel,
and a causal depthwise convolution of width four. Residual dropout is 0.1.
The final temporal representation is $h_i = h_i^((2))$.

== Carried-state correction

Each recording has independent convolution and state-space caches for both
layers. The convolution cache retains the preceding projected inputs, and the
selective-state cache has shape $256 times 16$ per layer. A chunk boundary
changes execution and gradient storage, not the definition of the observed
sequence. Neither cache is reset at an ordinary chunk boundary or when the
current CAN ID changes.

To make the carried-state correction explicit, let a chunk start after frame
$b$, with incoming state $S_(b,c,n)$. Let $S_(j,c,n)^((0))$ denote its
zero-initial-state scan after $j$ chunk-local steps, using the same inputs and
the correctly carried convolution history. By linearity in the incoming state,

$ S_(b+j,c,n) = S_(j,c,n)^((0))
  + exp(A_(c,n) sum_(r=1)^j Delta_(b+r,c)) S_(b,c,n). $ <state-carry>

The official CUDA path contracts the second term with $C_(b+j,n)$ and adds
it to the zero-initial-state scan output before the SiLU output gate. It also
returns the corrected final state and updated convolution history to the next
chunk. No division by a potentially vanishing decay factor is required.
With fixed weights and dropout disabled, chunking implements the same causal
recurrence, subject to floating-point evaluation order.

= Appendix C. Historical auxiliary payload objective

The retained joint-objective comparator adds a factorized categorical byte
predictor. Its inputs are the preceding bus state, preceding same-ID state
(zero if absent), and the current 35-field header, excluding the current payload.
A width-128 SiLU hidden layer produces eight 256-class distributions.
Its loss is mean byte negative log likelihood over valid bytes from
verified-normal training recordings with verified payload lengths. The historical
joint objective is classifier BCE plus that byte loss, each normalized by its
own eligible window count. The active classifier-only core omits the predictor
and its loss while retaining raw payload inputs to classification.

= Appendix D. Optional exponential moving average

An optional EMA variant maintains a parameter shadow alongside the live model,
motivated by the weight-averaging study of Morales-Brotons et al.
@moralesbrotons2024ema. Initialize $overline(theta)_0 = theta_0$, and after actual
optimizer update $u$, apply

$ overline(theta)_u = beta overline(theta)_(u-1) + (1-beta) theta_u, quad beta = 0.999. $ <ema>

There is no warmup, bias correction, extra optimizer, or averaging of timing
buffers. Windows without an optimizer step leave the shadow unchanged.
Live and EMA parameters are evaluated with separate temporal and graph states
over the same ordered validation frames and the same fitted timing buffers.
Each variant has its own earliest-best-AP checkpoint selector. Evaluation
restores live parameters before training resumes. Checkpoints preserve live
parameters, optimizer and RNG state, and the EMA shadow and update count, so
selection by EMA does not replace the live training trajectory.
The decay is an engineering choice; published EMA results on other training
settings do not establish an improvement for this CAN model.

= Appendix E. Optional vehicle-profiled ID novelty

Separately from neural training, a saved-score diagnostic supplements classifier
decisions with a fixed ID rule. This adapts the unused-ID filtering idea in FIDS
@lee2023fids, rather than reproducing its complete whitelist/blacklist system.
For vehicle $v$, freeze the union of IDs from its verified-normal training
queries:

$ cal(I)_v = union_(r in cal(R)_v^"normal-train") {a_i : e_i in r}, quad
  n_i = ind[a_i ∉ cal(I)_v]. $ <novelty>

Vehicles without an approved profile abstain, represented by $n_i=0$ for the
combined decision and a separate false support mask. Query frames never update
the profile. This rule requires known-vehicle normal coverage and does not
claim that an unfamiliar numeric ID is malicious on a new vehicle.
For a chosen classifier threshold $eta$, the combined decision is

$ d_i = n_i or ind[p_i >= eta]. $ <union>

To compare decisions at a matched empirical normal-frame false-positive budget
$rho$, use only the $N$ verified-normal source-validation frames. Allow
$B = floor(rho N)$ false positives, reserve the fixed novelty rule's false
positives first, and fit the classifier threshold on the remaining nonnovel
normal frames using the remaining allowance. If novelty alone exceeds $B$,
the combined operating point is infeasible. Tied scores are kept together;
the conservative threshold may leave budget unused. Diagnostic budgets are
$rho in {0, 10^(-5), 10^(-4), 10^(-3)}$.
These decisions do not define a combined probability or ranking score, and
selection-data thresholds are not an independently calibrated deployment rule.

= Appendix F. Implementation and reproduction map

Revision `bd0ba66` remains the historical method implementation anchor. The
completed comparisons and external assessment retain their own frozen source,
configuration, dependency, and artifact identities in the evidence bundles.
The 27 December editorial revision updates repository guidance without changing
those identities, the numerical method, or the reported results. Capacity guards
and checkpoint/coverage validation remain implementation contracts described in
the repository reference.

#figure(
  table(
    columns: (1.05fr, 1.3fr, 1.65fr),
    inset: 5pt,
    align: left,
    table.header([*Component*], [*Specification*], [*Current or archived anchor*]),
    [Observation], [51 fields; raw bytes and timing], [`EventGraphMamba.fields`],
    [Temporal], [2 layers; width 128; state 16], [`mamba_chunk`; `_execute`],
    [Graph], [Latest preceding state per ID], [`_graph_aggregate`; `_readout_batched`],
    [Training], [BCE; AdamW; chronological TBPTT], [`training_step`; `EventStreamWindows`],
    [EMA], [Optional; decay 0.999], [`ParameterEMA`; classifier EMA preset],
    [Novelty], [Frozen vehicle-local normal ID union], [Archived `fit_normal_id_profiles` and diagnostic report; live `id_novelty` scoring],
    [Metrics], [Exact tied-score frame AP], [`EventScores`; `frame_metrics`],
  ),
  caption: [Repository map with the archived novelty-fitting workflow identified
    explicitly. The current classifier-core preset is
    `configs/experiments/graph_mamba_events_classifier_core.yml`; the EMA
    variant extends it with `graph_mamba_events_classifier_ema.yml`.],
  kind: table,
)

The source-only novelty fitter and saved-score diagnostic workflows are archived
with their original implementations and evidence. Their retirement is recorded
in `archives/detector-source-workflows-2026-12-17.json` and
`archives/source-workflows-2026-12-16.json`. Live novelty scoring consumes frozen
profiles through `graphids.data.context.id_novelty`; it does not fit a replacement
profile from query traffic.

The current command surface is `gx` (also `python -m graphids`). `gx exp config`
checks launch metadata without constructing models or opening recording data;
`gx exp launch` and `gx exp submit` execute or schedule a configured Lightning
run. `gx comparison` provides the separate shared-study preparation, training,
reporting, and assessment commands. Numerical work requires a Slurm allocation.
Current code and presets support new experiments; reproducing a reported
historical run requires its frozen implementation and environment. The paper
draft guide, `docs/drafts/README.md`, separates compilation from archived evidence
regeneration. Post-study repository cleanup has static checks; runtime parity
and checkpoint validation of the current checkout remain pending.

]

#methodology-main()
#pagebreak()
#set heading(numbering: none)
#methodology-appendices()
#bibliography("model-methodology.bib", style: "ieee", title: "References")
