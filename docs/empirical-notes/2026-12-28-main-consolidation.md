# Main-branch consolidation — December 28, 2026

The merge joins previous `main` revision `a8b505f` and work-branch revision
`3c47adb`. The work branch supplies the current implementation, configuration,
tests, paper and completed study evidence. Its later module consolidation and
workflow retirements supersede the earlier detector refactor on `main`.

The four December 7 detection-consolidation and payload-calibration Markdown
and JSON records are retained byte-for-byte from the previous `main`. Their
measurements, test receipts and commands apply to their original implementations.
The original dataset-selection guide is retained unchanged in
`docs/drafts/archive/dataset-selection-2026-12-07.md`; the live reference describes
current study boundaries and points to that historical guide.

The [recovery inventory](../../archives/main-consolidation-2026-12-28.json)
records both parent identities, the previous-main archive and SHA256, and each
superseded or preserved main-branch change. Restore the complete archive with its
configuration and dependencies to reproduce its detector and dataset-audit
workflows. Retired scripts and compatibility wrappers are not reintroduced into
the current runtime. Both parent histories remain in the merge ancestry.

Validation uses static checks and document compilation. Runtime tests and
numerical parity remain deferred under the existing compute-budget constraint;
historical test results do not validate this consolidated checkout. Original
publication artifacts and their evidence manifests remain unchanged.
