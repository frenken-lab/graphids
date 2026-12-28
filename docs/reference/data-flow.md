# Event data flow

Every observed CAN frame is retained in physical order:

```text
immutable CAN CSV + reviewed recording manifest
  → corpus-specific parsing and provenance validation
  → lossless event arrays keyed by recording identity
  → chronological chunks with separate recording state
  → payload, identifier and causal timing features
  → shared Mamba encoder
  → attention over earlier CAN-ID states
  → current-frame classifier score
  → score artifacts with exact row-coverage checks
```

`graphids/data/recordings.py` defines recording identities and permitted roles.
`graphids/data/events.py` owns cache construction and stream scheduling;
`graphids/models/event_graph_mamba.py` owns features, learned state and prediction.
`graphids/evaluation.py` publishes score artifacts and checks coverage.

The active representation is `can_event`. Equal timestamps and duplicate frames
remain present; decreasing clocks fail ingestion. Labels supervise losses and
metrics and never enter the model's feature vector. Unknown-label frames advance
history without supervised classification loss. State resets per recording and
continues across chunks; gradients stop at chunk boundaries. Timing normalization
uses verified-normal training traffic and stays frozen during evaluation.

The public test loader reuses the source validation role. Independent target
assessment uses a separate reviewed roster and acquisition checks.

See the [repository walkthrough](repository-walkthrough.md),
[event data architecture](data-architecture.md) and
[model contract](graph-mamba-events.md) for the owning interfaces.
