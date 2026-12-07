# Additive candidate export and calibration — December 6, 2026

The [additive source composition](2026-12-06-additive-timing.md) now has a
versioned executable research bundle and an approved-normal calibration path.
The [command reference](../reference/independent-detection.md#additive-research-candidate-schema-3)
describes export and the schema-3 contract. [Hash-bound pointers](2026-12-06-additive-bundle.json)
identify the candidate, verification report and readiness receipt. This export
does not select a replacement or establish independent performance.

## Allocation and calibration contract

Schema 3 binds an explicit `base_policy` to the composed `gap_additive` policy.
The base classifier threshold, novelty rule, original gap allocation, normal
exposure, allowance and achieved FP must match the composition. Its gap threshold
must match the legacy branch in the frozen parallel specification. The binary
composed specialist uses threshold one. Both gap branches must remain active;
the original normal profiles, added-ID mask and unchanged legacy statistics are
validated through the same profile-extension contract as schema 2.

Approved-normal calibration fits the base classifier and original gap thresholds
using the frozen allocation. It computes one total integer normal-frame FP
allowance, subtracts novelty detections, then splits the remainder between the
classifier and original gap. The missing-ID threshold is independently set
strictly above all its supported normal scores, with zero FP allowance. It
cannot spend that total allowance again. The composed normal decisions must
exactly equal the recalibrated base's decisions.

Calibration refuses unsupported classifier/gap exposure, disabled or nonfinite
thresholds and an infeasible base budget. It cannot fit profiles, change the
allocation or silently disable a branch. Updated base/branch metadata, evidence
and decisions are published consistently. Evaluation restores that frozen
system and approved roster without adaptation. Recalibration on a new acquisition
does not promise preservation of original source alerts or independent attack
recall. Schema 1 and the conservative schema-2 calibration semantics remain
available and distinct.

## Verification and real source export

CPU Slurm job **17637522** passes **237 tests**, with 45 GPU/Slurm cases deselected.
The new budget oracle uses 100,000 normal frames and a ten-frame total allowance:
one novelty detection reserves one frame, the 25% original-gap share receives
two of the remaining nine, and the classifier receives seven. The missing-ID
branch receives zero. Other new checks cover metadata mismatches, rejection of
cross-schema reuse, insufficient branch exposure, saved calibrated evidence and
decisions, chunk parity, and rejection of an unapproved roster before opening
even an intentionally inaccessible checkpoint. Both conservative and additive
source export fixtures pass, including corrupted-sidecar rejection.

H100 CUDA job **17637538** passes the additive calibration/evaluation fixture
and exports the real research candidate. Export replays all **12,758,965 source
validation rows** with 16,384-frame statistical chunks, reproducing saved gap,
novelty, missing-ID and composed evidence and support exactly. It reproduces
per-recording decisions/counts, checks every original frame alert survives, and
requires original normal FP to remain 303. The earlier additive source replay
used 8,191-frame chunks. These are repeated checks on the same reused cohort.

Export also verifies **1,408 classifier frames**, up to 128 from each of 11 source
validation recordings. Maximum absolute probability differences are
**1.862645149230957e-09** against saved evidence and
**1.3969838619232178e-09** against standalone execution. Fitted buffers remain
unchanged. Full-cohort classifier evidence is retained from the original source
report; classifier verification is bounded to those prefixes. No neural fit or
new full-cohort classifier inference run occurred.

| Frozen source candidate | Non-DoS TP / 4,606 | Non-DoS recall | All-negative FP / 12,722,481 | Normal FP / 3,248,139 | DoS TP / 31,878 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original selection + missing-ID timing | 4,234 | 91.9236% | 8,231 | 303 | 31,867 |

These reproduce the prior source experiment and provide no new independent
detection evidence. All **130 candidate artifacts** match their manifest and all
**147 captured implementation files** match the current code. Parent source,
refinement, additive and conservative candidate pointers remain hash-identical,
as do the **19 original publication/provenance artifacts**. Ruff, formatting,
docs lint, strict MkDocs and diff checks pass.

## Assessment status and next work

Metadata preparation for the real template returns **`not_ready`**, approving
zero evaluation recordings. The template lacks a matching source-manifest
identity, reviewed source acquisition/replay groups, reviewer evidence and
approved evaluation records. It opens no assessment recording or checkpoint
weights. The passing CPU/CUDA calibration and evaluation runs use explicitly
synthetic fixtures; they do not approve real traffic.

The schema-3 system is available for review and an assessment under an explicitly
frozen protocol when an approved roster exists. Acceptance constraints remain
unset and the original selected system is unchanged. Agree the all-negative FP
cap and its reference population before selecting a candidate; the additive
source composition preserves family recall relative to the original but adds
four FP. Complete provenance review, freeze calibration/evaluation acquisition
groups and then run one locked assessment. Remaining source detection work is
causal payload context for supported-ID weaknesses, without a new full neural
fit or attack-ID-specific threshold search.

Receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/additive-bundle-20261206T160611Z/`.
