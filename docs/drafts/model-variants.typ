// Shared by methodology and results; keeps implementation status consistent.
#figure(
  text(size: 9pt, table(
    columns: (1.15fr, 1.65fr, 1.7fr),
    inset: 5pt,
    table.header([*Variant*], [*Execution and objective*], [*Evidence available*]),
    [Historical joint],
    [Full execution; classifier BCE plus normal-only byte loss],
    [Completed source-selection fits; three-seed graph controls],
    [Historical classifier-only objective],
    [Full execution; zero payload-loss weight; payload computation retained],
    [Completed seed-42 source-selection fit],
    [Stripped classifier core],
    [Classifier execution; BCE; no payload predictor],
    [Source comparisons and graph controls; CTAT + HCRL training; bounded frozen CAN-MIRGU assessment],
    [Optional EMA core],
    [Live and averaged parameters scored with separate causal states],
    [Implementation checks; learning-quality benefit unmeasured],
    [Fixed ID novelty],
    [Frozen normal-training vehicle profiles; OR decision on saved scores],
    [Reused-source diagnostic; independent confirmation pending],
  )),
  caption: [Implementation and evidence status. The historical weight-zero
    objective and the stripped classifier core are distinct implementations.
    Historical controls reuse source validation; the stripped core also has a
    separate frozen external-dataset point assessment without acquisition CIs.],
  kind: table,
) <variants>
