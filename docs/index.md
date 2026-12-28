# GraphIDS

GraphIDS studies attacker-origin detection for individual CAN frames. Payload,
identifier and timing features enter a shared Mamba encoder in bus order. Causal
attention retrieves the latest earlier state per CAN ID before classification.
Start with the [model explanation and three-frame example](reference/graph-mamba-events.md).

The classifier core is the current implementation baseline, with completed
three-seed source comparisons and a frozen external-dataset assessment.
GraphIDS has mixed source rankings and poor frozen CAN-MIRGU transfer; see the
[assessment record](https://github.com/frenken-lab/graphids/blob/main/docs/empirical-notes/2026-12-15-mirgu-frozen-assessment.md).
Historical comparisons remain separate;
the optional EMA has implementation checks but no measured quality benefit. Source
validation has been reused for selection and diagnostic thresholds. Independent
acquisition uncertainty and independent normal calibration remain unresolved;
the public test loader currently reuses validation.

## Where to start

- **[Repository walkthrough](reference/repository-walkthrough.md)** — follow a
  recording through the model and understand the two training workflows.
- **[Model and evidence](reference/graph-mamba-events.md)** — architecture,
  state, training and which variants have been measured.
- **[Module responsibilities](responsibilities.md)** — one-page map of
  what every layer owns from experiment YAML through runtime execution.
- **[Config system](reference/config-architecture.md)** — how an
  experiment YAML becomes a validated run, including how to inspect inheritance.
- **[Data architecture](reference/data-architecture.md)** — raw rows,
  explicit representations, materialized views, and discovery/hypotheses.
- **[Decisions](decisions/README.md)** — the ADR log. Permanent
  verdicts on the tools and patterns that got adopted or rejected.
- **[Research code style](reference/research-code-style.md)** — readable scientific
  logic, boundary validation, and behavior-focused tests.
- **[API Reference](api/config.md)** — auto-generated from docstrings.

## Source

- Repo: <https://github.com/frenken-lab/graphids>
- CAN decoding and relationship research: [can-discovery](https://github.com/frenken-lab/can-discovery) (private lab repository).
- Runtime docs (this site): built from
  [`docs/`](https://github.com/frenken-lab/graphids/tree/main/docs).
