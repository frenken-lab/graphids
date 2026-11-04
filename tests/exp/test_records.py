"""Tests for the new experiment manifest + event journal seam."""

from __future__ import annotations


def test_custom_journal_names_are_used_by_status_and_exports(tmp_path):
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.records import record_status, summarize_run, write_config
    from graphids.exp.tracking import discover_runs, load_ingest_payload

    run = RunConfig(
        name="custom",
        stage="test",
        outputs=OutputConfig(
            run_dir=tmp_path / "run",
            manifest_name="custom.json",
            events_name="history.jsonl",
        ),
    )
    write_config(run)
    record_status(run, "finished", result={"metrics": {"ap": 0.8}})
    summary = summarize_run(run.outputs.run_dir)
    assert summary.status == "finished"
    assert summary.last_event == "run_finished"
    assert discover_runs(tmp_path) == [run.outputs.run_dir]
    assert load_ingest_payload(run.outputs.run_dir)["metrics"] == {"ap": 0.8}
