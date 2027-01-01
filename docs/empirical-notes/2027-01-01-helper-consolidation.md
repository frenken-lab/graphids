# Helper consolidation — January 1, 2027

This cleanup starts from clean `main` revision `8581e02`. It changes helper
ownership and interface presentation without running pytest, Slurm operations,
model loading or numerical work. The compute-budget constraint remains in force.

## Changes

- `data/recordings.py` now owns `recording_digest`, alongside `Recording`.
  Event-cache construction, comparison preparation, transfer replay and paired
  assessment analysis import it directly. Its serialization and hash calculation
  are unchanged. The independent cache verifier retains its own implementation.
- Detector sidecar and assessment publication call `_fs.atomic_write_json`
  directly, replacing the one-line `detection/io.py` wrapper. All nine production
  calls and ten fixture/test calls retain `allow_nan=False`. Destinations are
  already `Path` objects: production code constructs them from directories that
  already require path methods, and fixtures construct them from `tmp_path`.
- CLI callbacks and commands have explicit return annotations. Artifact links,
  recording digests, cache materialization and detector publication interfaces
  now annotate their established inputs/outputs. CLI command order, arguments,
  defaults, output and allocation gates are unchanged.
- Filesystem primitives remain separate from Pydantic artifact schemas. No
  compatibility wrappers, new configuration schemas or serialized class moves
  are introduced.

## Verification

- Ruff lint and formatting checks, syntax parsing and whitespace checks pass.
- All **34** root/group/command help invocations pass in fresh processes with
  Torch, Lightning, NumPy, SciPy, scikit-learn and Mamba imports blocked. Their
  exit codes, stdout and stderr match the pre-edit baseline exactly.
- AST comparison covers **114** Python files. After excluding imports,
  function annotations/docstrings, the relocated digest and the explicitly
  expanded strict JSON wrapper calls, source trees match. The relocated digest
  body is separately identical. Every former JSON-wrapper call has an explicit
  false `allow_nan` keyword, and no caller imports either helper from its old
  owner.
- All **seven** model files and the independent cache verifier remain
  byte-identical. The **230** pre-existing tracked files under drafts, empirical
  notes and archives retain their hashes. This is a file-preservation count,
  not an expanded scientific-evidence or test count.
- Documentation lint and the strict documentation-site build pass.

These checks establish source preservation and CLI presentation, not numerical
parity, checkpoint compatibility or runtime correctness. Existing scientific
tests are retained; fixture edits only replace the strict JSON helper calls and
their imports. Current-checkout CPU tests, checkpoint/resume checks, dependency
installation verification and the transfer-input audit remain pending under the
existing compute constraint.
