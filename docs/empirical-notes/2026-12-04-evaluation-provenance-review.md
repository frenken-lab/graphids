# Independent-evaluation provenance review

The review resolves the 12 curated vehicle-identity conflicts by exact upstream
hashes and identifies 16 additional upstream normal-log leads. **No evaluation
recording is approved.** Replay-base/acquisition lineage and file-level historical
use still need evidence. No target predictions, numeric model outcomes, checkpoint
parameters or local candidate traffic were opened.

## Verified identities

The original Bitbucket README and Figshare version 1 assign one unknown vehicle
to `set_01`. The publisher's [version 2 description](https://data.dtu.dk/articles/dataset/can-train-and-test/24805533/2)
clarifies Silverado for `test_02` and Traverse for `test_04`.
That clarification alone would not prove the local files' identities.

All 12 conflicted canonical CSV hashes match the corresponding
`2011-chevrolet-traverse/post-attack-labeled/` files in commit
`7268a6f564b7a1d4ad2bec089b60abaf68e18bdf` of `can-ml`:

| Attack filename | Verified numbered captures |
| --- | --- |
| double | 3, 4 |
| triple | 3, 4 |
| fuzzing | 3, 4 |
| interval | 3, 4 |
| speed | 3, 4 |
| systematic | 3, 4 |

This resolves the vehicle identity for their exact aliases. The new
[inventory projection](../drafts/evaluation-review/identity-corrected-inventory.json)
also clears the inherited identity conflict on the linked interval candidate.
Among the 232 original canonical files, the projection has 54 prior-use/inspection
exclusions, 75 requiring provenance/inspection review and 103 requiring ingestion
review. Its 178 provisional files include the 12 formerly identity-excluded files;
the original December 2 candidate count remains 166 in the preserved evidence.
Identity correction does not establish an independent acquisition or clear prior use.

## Additional normal logs

Pinned `can-dataset` commit `c7e146cc75a5bac5d79e2a064e300e2276d24c51`
lists 32 standard normal logs across the four vehicles. Sixteen correspond to the
curated normal captures; 16 additional logs are outside that curated inventory.
Full remote streaming checked declared lengths and recorded all 32 hashes, row
counts and recording clocks without retaining traffic. The additional 16 contain 9,004,249 rows and
5,616.110 seconds of summed spans before acquisition grouping.

| Vehicle | Additional logs requiring lineage/use review |
| --- | --- |
| Impala | accessory-3/4, attack-free-3/4 |
| Traverse | accessory-3/4, attack-free-3/4 |
| Silverado | accessory-1/2, attack-free-1/2 |
| Forester | accessory-1/2, attack-free-1/2 |

These are leads for provenance review. Different filenames, recording times or
hashes do not prove independence from replayed training or selection traffic.
Clock/hash checks also do not replace full payload/ingestion verification.

## Historical inspection

Read-only queries of the available MLflow databases found 99 runs with evaluation
metric names across the four CTAT datasets. The audit read metric names, selected
data parameters and run metadata, without numeric outcomes or prediction arrays.
The recorded legacy loader constructs test datasets for every present registered
test directory, but available run metadata does not attribute every scored row to
a file. Broader historical use therefore remains unresolved. Missing file-level
records cannot establish that a provisional capture was untouched.

## Next evidence required

Trace the 16 upstream normal leads and proposed injection captures to original
driving acquisition/session identities, including replay bases and derived
variants. Reconcile the legacy test runs with exact input manifests or archived
cache metadata, and disclose any use outside those records. Freeze a roster only
after those group-level checks and ingestion review pass. The existing historical
checkpoints and source diagnostic thresholds remain locked; evaluation and
calibration roles remain empty.

## Artifacts and verification

The [review bundle](../drafts/evaluation-review/README.md) preserves identities,
the projected inventory, publisher metadata and artifact hashes. The frozen
provenance-only plan is `configs/recording_reviews/ctat_evaluation_provenance_v1.json`;
the runner is `scripts.event_evaluation_review`.
CPU job **58149706** audited historical metadata. CPU job **58149731** passed 18
focused tests and all 44 remote checks. Final CPU job **58149773** passed 19 tests,
an offline identity/group/hash recount, Ruff, docs lint, strict site build and the
updated results manuscript compilation. Receipts are recorded in the bundle's
`validation.json`.
Original publication evidence, model settings and score artifacts are unchanged.

External receipts:
`/fs/ess/PAS1266/graphids/dev/rf15/experimentruns/evaluation-provenance-20261204T151115Z/`.
