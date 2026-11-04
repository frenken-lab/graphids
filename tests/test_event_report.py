"""Shared report boundaries preserve source identity and published evidence."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from graphids._fs import file_hash
from scripts.event_report import load_pilot, write_report
from tests.event_fixtures import source_dm


def test_pilot_report_checks_inputs_and_preserves_metrics_and_provenance(tmp_path):
    dm = source_dm(tmp_path)
    pilot_root = tmp_path / "pilot"
    pilot_root.mkdir()
    cfg = yaml.safe_load(
        Path("configs/experiments/graph_mamba_events_source.yml").read_text()
    )
    cfg["config"]["data"].update(
        manifest_path=dm.manifest_path,
        cache_root=str(dm.cache_root),
        datasets=dm.datasets,
    )
    (pilot_root / "configuration.yml").write_text(yaml.safe_dump(cfg))
    checkpoint = tmp_path / "base.ckpt"
    checkpoint.write_bytes(b"checkpoint identity")
    pilot = dict(
        status="finished",
        checkpoint=str(checkpoint),
        checkpoint_sha256=file_hash(checkpoint),
        source_manifest_digest=dm.manifest.digest,
    )
    receipt = pilot_root / "pilot.json"
    receipt.write_text(json.dumps(pilot))
    loaded, saved = load_pilot(tmp_path)
    assert loaded.manifest == dm.manifest and saved == pilot
    for field, value in (
        ("status", "running"),
        ("checkpoint_sha256", "0" * 64),
        ("source_manifest_digest", "0" * 64),
    ):
        receipt.write_text(json.dumps(pilot | {field: value}))
        with pytest.raises(ValueError, match="pilot incomplete|source manifest"):
            load_pilot(tmp_path)
    receipt.write_text(json.dumps(pilot))

    report = dict(status="finished", metrics=dict(frame_ap=0.75, payload_ap=None))
    output = tmp_path / "report"
    write_report(
        output,
        report,
        loaded.manifest,
        [receipt, checkpoint],
        "report text\n",
        provenance=dict(checkpoint_sha256=pilot["checkpoint_sha256"]),
    )
    published = json.loads((output / "report.json").read_text())
    assert published["metrics"] == report["metrics"]
    assert published["provenance"]["checkpoint_sha256"] == pilot["checkpoint_sha256"]
    assert published["provenance"]["inputs"] == {
        str(p): file_hash(p) for p in (receipt, checkpoint)
    }
    assert json.loads((output / "source-manifest.json").read_text()) == json.loads(
        json.dumps(asdict(dm.manifest))
    )
    assert (output / "report.md").read_text() == "report text\n"
    assert (output / "working-tree.diff").exists()
    before = (output / "report.json").read_bytes()
    report["metrics"]["frame_ap"] = float("nan")
    with pytest.raises(ValueError):
        write_report(output, report, loaded.manifest, [receipt], "invalid\n")
    assert (output / "report.json").read_bytes() == before
