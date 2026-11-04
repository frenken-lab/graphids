"""Shared input checks and publication for source-only diagnostic reports."""

from __future__ import annotations

import json
import os
from dataclasses import asdict

from graphids._fs import atomic_write_json, file_hash
from graphids.paths import PROJECT_ROOT


def load_pilot(root):
    """Load a finished pilot and its reviewed source data, checking their identity."""
    from graphids.exp.config import ExperimentConfig
    from graphids.exp.run import build_component

    pilot = json.loads((root / "pilot/pilot.json").read_text())
    if (
        pilot["status"] != "finished"
        or file_hash(pilot["checkpoint"]) != pilot["checkpoint_sha256"]
    ):
        raise ValueError("pilot incomplete or base checkpoint changed")
    cfg = ExperimentConfig.from_yaml(root / "pilot/configuration.yml")
    dm = build_component(cfg.config["data"])
    dm.setup()
    if dm.manifest.digest != pilot["source_manifest_digest"]:
        raise ValueError("source manifest identity differs")
    return dm, pilot


def write_report(output, report, manifest, inputs, text, *, provenance=None):
    """Publish the common report bundle, retaining each analysis's provenance fields."""
    from graphids.exp.slurm import dependency_versions
    from scripts.event_model_gate import source_provenance

    git_head, diff, hashes = source_provenance(PROJECT_ROOT)
    report["provenance"] = dict(
        git_head=git_head,
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        source_manifest_digest=manifest.digest,
        inputs={str(p): file_hash(p) for p in inputs},
        source_hashes=hashes,
        dependency_versions=dependency_versions(),
    ) | (provenance or {})
    for name, value in (
        ("report.json", report),
        ("source-manifest.json", asdict(manifest)),
    ):
        atomic_write_json(output / name, value, allow_nan=False)
    (output / "working-tree.diff").write_bytes(diff)
    (output / "report.md").write_text(text)
    print(f"Complete: {output / 'report.md'}", flush=True)
