from __future__ import annotations

import json

import mlflow
from typer.testing import CliRunner


def _log_run(
    *,
    tracking_uri: str,
    dataset: str,
    variant: str,
    phase: str,
    metrics: dict[str, float],
    group: str | None = None,
) -> str:
    group = group or phase
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(f"graphids/{dataset}/{group}")
    with mlflow.start_run(run_name=f"{variant}_{dataset}_seed42") as run:
        mlflow.set_tags(
            {
                "graphids.phase": phase,
                "graphids.group": group,
                "graphids.variant": variant,
                "graphids.dataset": dataset,
            }
        )
        mlflow.log_metrics(metrics)
        return run.info.run_id


def test_query_result_view_latest_per_variant(tmp_path):
    from graphids.cli.app import app
    from graphids.exp.results import query_result_view

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    old_run = _log_run(
        tracking_uri=tracking_uri,
        dataset="hcrl_sa",
        variant="temporal_gat",
        phase="test",
        group="temporal",
        metrics={"test/classification_frame_ap": 0.1},
    )
    latest_run = _log_run(
        tracking_uri=tracking_uri,
        dataset="hcrl_sa",
        variant="temporal_gat",
        phase="test",
        group="temporal",
        # Older runs may omit the phase prefix on their metric names.
        metrics={"classification_frame_ap": 0.9, "payload_frame_ap": 0.8},
    )
    mlflow.set_tracking_uri(tracking_uri)

    rows = query_result_view(view="any", datasets=["hcrl_sa"])

    assert len(rows) == 1
    assert rows[0].run_id == latest_run
    assert rows[0].run_id != old_run
    assert rows[0].metrics["test/classification_frame_ap"] == 0.9
    assert rows[0].metrics["test/payload_frame_ap"] == 0.8
    cli = CliRunner().invoke(
        app,
        [
            "exp",
            "results",
            "--view",
            "any",
            "--tracking-uri",
            tracking_uri,
            "--dataset",
            "hcrl_sa",
            "--variant",
            "temporal_gat",
            "--format",
            "json",
        ],
    )

    assert cli.exit_code == 0, cli.stderr
    assert latest_run in cli.stdout
    assert '"test/classification_frame_ap": 0.9' in cli.stdout


def test_results_defaults_find_pooled_fits_and_allow_explicit_historical_queries(
    tmp_path,
):
    from graphids.cli.app import app

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    pooled_fit = _log_run(
        tracking_uri=tracking_uri,
        dataset="pooled_can",
        variant="classifier_core",
        phase="fit",
        metrics={"val/classification_frame_ap": 0.7},
    )
    historical_fit = _log_run(
        tracking_uri=tracking_uri,
        dataset="hcrl_sa",
        variant="historical_fit",
        phase="fit",
        metrics={"val/classification_frame_ap": 0.6},
    )
    historical_test = _log_run(
        tracking_uri=tracking_uri,
        dataset="hcrl_sa",
        variant="historical_test",
        phase="test",
        metrics={"test/classification_frame_ap": 0.5},
    )
    arguments = ["exp", "results", "--tracking-uri", tracking_uri, "--format", "json"]
    runner = CliRunner()

    default = runner.invoke(app, arguments)
    assert default.exit_code == 0, default.exception
    rows = json.loads(default.stdout)
    assert {row["run_id"] for row in rows} == {pooled_fit, historical_fit}
    assert all(row["phase"] == "fit" for row in rows)
    pooled_row = next(row for row in rows if row["dataset"] == "pooled_can")
    assert pooled_row["val/classification_frame_ap"] == 0.7

    selected = runner.invoke(app, [*arguments, "--dataset", "hcrl_sa"])
    assert selected.exit_code == 0, selected.exception
    assert [row["run_id"] for row in json.loads(selected.stdout)] == [historical_fit]

    historical = runner.invoke(
        app, [*arguments, "--view", "any", "--dataset", "hcrl_sa"]
    )
    assert historical.exit_code == 0, historical.exception
    assert [row["run_id"] for row in json.loads(historical.stdout)] == [historical_test]
