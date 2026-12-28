# Test invariants

Tests protect behavior shared by current workflows. They do not preserve retired
report layouts, historical preset choices, script import paths or counts of tests.
Run every pytest command in a Slurm allocation with the project environment.

| Invariant | Main coverage |
| --- | --- |
| Every physical row, timestamp tie, ID, payload byte and label survives; malformed inputs fail before publication | `test_recording_verification`, `test_recording_reuse`, `test_recording_provenance`, `test_mirgu`, `test_hcrl`, `test_event_graph_mamba` |
| Fitting sees only reviewed training traffic; provenance/reuse closure never implies assessment approval | `test_event_context`, `test_event_vehicle_timing`, `test_recording_inventory`, `test_event_evaluation_review`, `test_event_transfer_review`, `test_detection_assessment` |
| Predictions cannot use future frames or labels; state resets per recording and survives chunk boundaries | `test_event_context`, `test_event_continuous`, `test_event_vehicle_timing`, `test_shared_comparison`, `test_detection_parallel` |
| Reference and optimized computations agree with independent numerical and gradient oracles | `event_reference`, `test_event_continuous`, `test_event_graph_ablation`, `test_event_classifier_core`, `test_detection_profiles` |
| Metrics preserve tied scores, unknown labels, support and acquisition denominators | `test_metrics`, `test_evaluation`, `test_shared_comparison`, `test_comparison_uncertainty` |
| Integer FP budgets, component abstention and calibration allocation remain exact | `test_detection`, `test_detection_additive_assessment`, `test_detection_assessment` |
| Scores/receipts bind content and complete physical coverage; partial/corrupt output cannot certify completion | `test_evaluation`, `test_detection_io`, `test_comparison_replay`, `test_comparison_audit` |
| Execution variants, retention, EMA and checkpoint resume preserve the intended optimizer/RNG/state contracts | `test_event_classifier_core`, `test_event_retention`, `test_event_ema`, `test_event_objectives`, `test_event_continuous` |
| Frozen source, durable job receipts and authoritative result journals survive later edits or failure | `exp/test_slurm_submit`, `exp/test_records`, `exp/test_run`, `exp/test_tracking`, `test_fs` |

Keep independent tuple/count, serial scan, gradient and literal bootstrap oracles.
Parameterize distinct causes of failure or implementations that need parity;
avoid crossing every setting when another invariant already covers that axis.
Helpers live in `event_fixtures.py`, rather than being imported from test modules.

Historical source experiment, source-candidate export and publication/report tests
were archived with their exact implementation. Their inventory is in
`archives/source-workflows-2026-12-16.json`. Current tests import library owners;
maintenance score packing is tested through `graphids.evaluation.pack_epoch`.

Dormant adjacent-byte and source-diagnostic tests are archived with their retired
implementations in `archives/research-reduction-2026-12-16.json`. Metric invariants
exercise `frame_metrics` directly; packed-score AP uses literal independent
precision endpoints. Reuse closure is checked through the live `source_groups`
operation, including unselected intermediates, rather than a test-only helper.
Its metadata cases also include an unselected minimum-path representative;
inventory cases check stable groups and conservative exclusions in both record
orders. Both callers use the closure helper owned by `data/inventory.py`.

Source-only detector grid selection, packed-score conversion and profile fitting/
publication are archived in `archives/detector-source-workflows-2026-12-17.json`
with their original tests and fixtures. Retained detector scoring tests use
explicit frozen tables and keep the independent serial count/probability oracle,
causal history, abstention, wide-ID and hash/coverage checks. Assessment fixtures
publish authored tiny profiles directly; they do not carry a replacement fitter.
Live normalizer fitting and exact-resume tests remain unchanged.
