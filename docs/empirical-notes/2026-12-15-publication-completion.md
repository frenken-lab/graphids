# Publication completion — December 15, 2026

The user authorized resolving the repeat-verification failure, incorporating the
completed source studies, assembling a full manuscript and advancing independent
evaluation review. This work adds no full model fit and does not alter the
December 11 transfer candidate locks or historical evidence.

External jobs, diagnostics and compiled review artifacts live under:

```text
/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/publication-completion-20261215T173140Z/
```

## Timing-profile failure

The original whole-study replay ran on an Ascend GPU host and failed before any
checkpoint inference because its CPU-trained histogram timing profile did not
equal the reconstructed profile. CPU audit **58407826** reconstructs the
histogram profile exactly. The GPU-trained profiles differ in only cell `[1, 2]`,
the fallback same-ID log-gap IQR: `0.3878465270910244` versus
`0.3878465270910243`, an absolute difference of `1.1102230246251565e-16`.
IDs and all other statistic cells match. GPU audit/replay **9083576** passed the
complementary reconstruction on the neural training platform and reproduced all
three remaining GRU checkpoints exactly with the original frozen inference
worker. On that host, all neural profiles match exactly while the tree differs
by the same single cell.

Exact profile reconstruction remains mandatory on each original platform.
There is no new tolerance, threshold adjustment, model refit or score rewrite.
The original failed receipt remains unchanged. Existing exact tree and graph
subset replays are retained. `replay-summary` verifies complete declared
method/seed coverage across workers, every source/model/score identity and the
replayed float32 value hashes before publishing a whole-study pass.
Aggregation job **58407885** passed all 12 checkpoints using the three original
histogram, six original graph and three newly completed GRU replays. Every
selection score and decision matches exactly. Platform-specific reproduction
does not establish bitwise portability across hosts; no numerical-kernel cause
beyond the observed platform-dependent difference is inferred.

## Completed studies

All 12 CTAT method/seed training reports and all four pooled-training reports
are complete. CPU job **58407842** passed **18 tests**, one GPU test deselected,
including replay-coverage failure cases, the synthetic training/assessment
workflow and acquisition uncertainty checks. It separately recomputes every
source metric, normal-budget threshold and checkpoint rule for the complete
three-seed cohort. The final receipt has `status: complete` and no missing runs.

| Method | Non-DoS AP, mean ± sample SD | Non-DoS TP, mean | All-negative FP, mean |
| --- | ---: | ---: | ---: |
| GraphIDS | 0.650178 ± 0.056528 | 3,606.0 | 4,333.0 |
| Graph-disabled | 0.617685 ± 0.001029 | 3,589.3 | 4,374.0 |
| GRU | 0.671475 ± 0.023103 | 3,921.7 | 9,445.3 |
| Histogram | 0.288900 ± 0.228696 | 1,157.0 | 2,259.7 |

GRU's mean non-DoS AP exceeds GraphIDS by 0.021297, although the paired
difference changes sign. GraphIDS produces fewer mean false positives. The
initial single-seed GraphIDS ranking advantage does not persist as a mean
advantage in this separately declared repeat cohort. These optimizer statistics
are descriptive, without independent-acquisition intervals or seed selection.

The pooled study's existing final summary and all four checkpoint replays passed
on December 12. Its GraphIDS non-DoS AP is 0.672059 with 3,667/4,606 TP and
15,088 all-negative FP, versus GRU 0.644265, 3,841 TP and 40,424 FP. The disabled
graph has AP 0.590921, 3,509 TP and 4,671 FP. The histogram threshold generates
zero alerts. These are single-seed CTAT selection measurements after pooled
CTAT + HCRL fitting, not HCRL accuracy or independent generalization.

## Manuscript

`docs/drafts/paper.typ` assembles an abstract, introduction, related work,
methodology, results, discussion, conclusion, technical appendices and one shared
bibliography. The component methodology and results drafts export content
functions and remain independently compilable; the full paper imports those
functions to avoid divergent numerical text or duplicate bibliographies.

Related work now includes primary sources for CGTS, MambaCNN and the MIDS
preprint, in addition to Mamba, TGN, GRU, FIDS and the dataset papers. Using Mamba
for CAN detection is not presented as a first. Published scores with other
observation units/protocols are not presented as matched comparative evidence.
The discussion distinguishes ranking, thresholded counts, optimizer variability,
checkpoint inference replay and independent acquisition evidence.

## Independent evaluation

The original three-model assessment protocol is preserved. ROAD has complete
28-capture format QC, but raw-message sender labels, acquisition grouping and
project prior use remain unresolved. The publisher explicitly provides injection
metadata rather than direct raw-message labels; no proxy labels are synthesized.

CAN-MIRGU is the leading frame-label-compatible review candidate. Its publisher
paper describes 0/1 frame labels for injection data and window labels for derived
suspension data. The latter stays excluded, together with derived masquerade
variants for this injection endpoint. Author-folder metadata provides 26 original
injection logs and 12 benign logs in six day folders. The earlier two-file format
review remains bounded; it is not a whole-corpus ingestion approval. Day folders
alone do not resolve original acquisition or replay relationships. The unmodified
publisher metadata also contains malformed/duplicate keys and is not silently
repaired.

The user has been asked for project/team prior-use history. An absent response
or absent local search hit cannot establish untouched data. No candidate roster
can be approved until that disclosure and original acquisition relationships
are supported. No target is scored and no target bootstrap runs in this review.

`publication-completion-evidence/independent-readiness.json` binds the unchanged
transfer protocol, lists all 38 candidate original-injection/benign files and
discloses the two historical format-only inspections. It also requires a
predeclared pure/mixed-DoS capture mapping before computing the non-DoS endpoint;
malformed interval metadata is not repaired or inferred from predictions.

Primary sources checked December 15:

- [CAN-MIRGU author paper](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf), collection and label contracts.
- [ROAD author paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879), section 6.2 raw-message metadata contract.
- [MambaCNN](https://doi.org/10.1186/s42400-025-00473-3), existing CAN-specific Mamba work.
- [MIDS preprint](https://arxiv.org/abs/2606.18599), bidirectional Mamba and masquerade/tampering scope.
- [CGTS](https://doi.org/10.1186/s42400-025-00365-6), message-window graph endpoint.

## Final verification

CPU job **58408047** completed with exit `0:0`: **270 CPU tests passed**, 47
were deselected, Ruff and formatting checks passed, documentation lint and strict
MkDocs passed, and all three Typst manuscripts compiled. The compiled full paper
has **17 pages**. The 18 focused tests above separately include the synthetic
training/assessment workflow inside an allocation. Visual review checked the
title/abstract page and comparison tables for layout and legibility.

All **64 historical evidence artifacts** retain their hashes. The completion
bundle adds **19 artifacts**, including final source metrics/replays, the
candidate registry, analysis identity, final manuscript-source identities and
the validation receipt. Its README received a final editorial description after
the job; the new bundle manifest was refreshed and all 83 local artifact hashes
rechecked. Numerical reports and validation receipts were not rewritten.
The final archived 14 manuscript sources/inputs match the live sources, and all
three local PDFs match the validated builds. The four locked assessment
mode/axis readiness checks still reject the unapproved roster; original model,
timing and threshold identities remain unchanged. No target prediction was made.
