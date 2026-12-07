# Dataset selection and audit

The registry lists six datasets, all present in the local lake. The current
event model trains one shared classifier on selected `set_01` and `set_03`
recordings. Historical experiment scope, recording roles and missing reviewed
manifests explain why the remaining data are unused.

The metadata-only December 7 audit inventories **333 CSV paths**. Those paths
include aliases and cross-vehicle test captures; they are not 333 independent
acquisitions. Dataset folder names do not establish the vehicle of each file.
All six dataset-root shortcuts resolve into `can-train-and-test-v1.5`.

| Dataset | Local CSV paths | Training recordings in the current manifest | Why other data are unused |
| --- | ---: | ---: | --- |
| `set_01` | 70 | 5 | Only reviewed `train_query` records train; validation, references and unassigned files have other roles. |
| `set_03` | 80 | 5 | Same selection rule; attack derivatives and replay backgrounds require reviewed grouping. |
| `set_02` | 74 | 0 | The reviewed Traverse captures have reserved target roles, and the configuration excludes this dataset. |
| `set_04` | 86 | 0 | Absent from the current event manifest; the review excludes Forester from the current protocol after earlier diagnostic inspection. |
| `hcrl_ch` | 10 | 0 | Registered and present, but absent from both the selected configuration and reviewed event manifest. |
| `hcrl_sa` | 13 | 0 | Registered and present, but absent from both the selected configuration and reviewed event manifest. |

## The exact training gates

The event datamodule first filters the manifest to configured datasets and
source roles. It then loads only `train_query` and `val_query` recordings.
Gradient updates use `train_query`; validation uses `val_query`. Reference roles
are retained in the source identity but do not become extra optimizer examples
in this event path. Reserved `target_*` recordings never enter source training.
Adding `set_02` to the dataset list alone would leave its target roles reserved.

The ten training recordings contain **8,526,701 frames**. They include normal
captures and labeled attack captures from Impala and Silverado. The classifier
uses both normal and positive frame labels. Statistical normal profiles use
only Impala `attack-free-2` and Silverado `attack-free-3`, totaling **2,977,070
frames**. Negative labels inside an attack capture do not certify that recording
as normal-training exposure.

The prepared `graph_mamba_events_classifier_core.yml` and the historical
classifier-only-objective configuration select the same ten training recordings.
The prepared core omits the neural payload head; the historical checkpoint used
full execution with payload loss weight zero. An audit of the prepared config
does not mean that configuration was trained. The existing detector comparisons
reuse the historical checkpoint.

## What the exclusions establish

The tracked multi-attack review explicitly reserves Traverse, records Forester's
earlier diagnostic inspection, and fixes the two-vehicle source study. Prior
inspection limits untouched-evaluation claims; a future training study could use
previously inspected data with disclosed provenance and a newly declared split.

The supplied review also records four files pending derivation review: Impala
`targeted_payload_fuzzing-1/2` and Silverado `valid_systematic-3/4`. It documents
malformed `fuzzing-3`, and holds random-ID fuzzing out of weight training. These
are file-level limitations within otherwise selected datasets.

The current CTAT inventory covers **310 CSV paths** through its existing aliases
and review entries. The **23 HCRL paths** have no entries in that supplied
file-level inventory. No HCRL model-quality rejection was found in the supplied
review. Vehicle/acquisition identity, payload and label semantics, clock handling,
reuse groups and ingestion compatibility remain unreviewed by this audit. This
report does not infer incompatibility from missing review evidence.

Using additional data would require reviewed identities and ingestion semantics,
closure of acquisition/replay reuse groups, disclosed prior use, and a new
training/validation/evaluation protocol with an explicit manifest. No such role
change or new training run is performed here. **Zero independent evaluation
recordings remain approved**; that remains the publication-confirmation blocker.

## Run the metadata-only audit

```bash
python -m scripts.event_dataset_audit \
  --config configs/experiments/graph_mamba_events_classifier_core.yml \
  --raw-root /fs/ess/PAS1266/graphids/raw \
  --system /path/to/frozen-candidate/system.json \
  --system-sha256 EXPECTED_SYSTEM_SHA256 \
  --review configs/recording_reviews/ctat_multiattack_v1.json EXPECTED_REVIEW_SHA256 \
  --inventory /path/to/identity-corrected-inventory.json EXPECTED_INVENTORY_SHA256 \
  --output /new/path/dataset-audit
```

Only `--config`, `--raw-root` and `--output` are required. `--review PATH SHA256`
can be repeated; `--inventory` and the paired `--system`/`--system-sha256` are
optional. Frozen-system input adds a separate historical scope, verifying its
configuration and source-manifest identity without opening checkpoint weights.

The audit writes `report.json`, `report.md` and `artifact-sha256.json` into a new
directory. It resolves inherited configuration, records dataset and role gates,
inventories sizes and resolved paths, retains supplied alias/reuse metadata, and
links reviewed raw-to-derived assignments to their actual manifest inputs.
Missing review evidence remains unresolved. All inherited config files and
supplied metadata carry hash identities. Missing manifests or altered supplied
hashes fail before publication; missing dataset roots are reported as absent.

The audit never reads CSV contents, predictions or checkpoint parameters, changes
roles, approves recordings or runs training. Filesystem shortcuts and existing
review aliases remain separate from proven acquisition independence. Unregistered
directories, including the container holding the six datasets, are listed without
being counted as extra datasets.
