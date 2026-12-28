# Dataset selection and audit

Training populations are declared by each experiment's reviewed manifest,
dataset list and recording roles. The dataset catalog records availability;
it does not approve recordings for training or independent evaluation.

The Lightning classifier-core preset inherits `set_01` and `set_03` from
`configs/experiments/graph_mamba_events_source.yml`. The separate comparison
studies include the initial CTAT cohort, source repeats, pooled CTAT + HCRL
training and a frozen CAN-MIRGU assessment. Their manifests and protocols remain
distinct; the dataset label `pooled_can` alone does not identify a population.
See [shared-model studies](shared-vehicle-comparison.md) for the completed
comparisons and assessment boundaries.

`gx exp config CONFIG.yml` validates and prints a Lightning experiment's expanded
configuration. `gx can audit --output REPORT.json` inventories catalog
compatibility. Recording, source and provenance review commands are described
in the [data flow](data-flow.md) and [CLI reference](../api/cli.md). Availability,
compatibility and missing reuse links do not establish acquisition independence.

The [December 7 dataset guide](https://github.com/frenken-lab/graphids/blob/main/docs/drafts/archive/dataset-selection-2026-12-07.md)
preserves the earlier six-dataset audit and its original command. Its population
counts and approval status describe that study, before the later pooled source
and frozen target work. Reproduce that audit with the complete previous-main
runtime recorded in the
[December 28 consolidation inventory](https://github.com/frenken-lab/graphids/blob/main/archives/main-consolidation-2026-12-28.json).
The `scripts.event_dataset_audit` entry point belongs to that archived runtime.
