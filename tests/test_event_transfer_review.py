"""Historical preparation must not be mistaken for confirmed scoring or approval."""

import json
import sqlite3

from graphids.data.inspection import (
    inspect_cache,
    inspect_history,
    project_inventory,
)


def test_historical_sql_never_reads_metric_values_or_unrelated_parameters(
    tmp_path, monkeypatch
):
    path = tmp_path / "history.db"
    with sqlite3.connect(path) as con:
        con.executescript(
            "CREATE TABLE experiments(experiment_id INTEGER,name TEXT);"
            "CREATE TABLE runs(run_uuid TEXT,name TEXT,status TEXT,experiment_id INTEGER);"
            "CREATE TABLE latest_metrics(run_uuid TEXT,key TEXT,value REAL);"
            "CREATE TABLE params(run_uuid TEXT,key TEXT,value TEXT);"
            "INSERT INTO experiments VALUES(1,'graphids/hcrl_ch/fusion');"
            "INSERT INTO runs VALUES('old','old','FAILED',1);"
            "INSERT INTO latest_metrics VALUES('old','test/ap',0.987654321);"
            "INSERT INTO params VALUES('old','dataset','hcrl_ch');"
            "INSERT INTO params VALUES('old','result_json','do-not-read');"
        )
    before = path.read_bytes()
    connect = sqlite3.connect

    def metadata_connection(*args, **kwargs):
        con = connect(*args, **kwargs)

        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and (table, column) == (
                "latest_metrics",
                "value",
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        con.set_authorizer(authorize)
        return con

    monkeypatch.setattr(sqlite3, "connect", metadata_connection)
    report = inspect_history(path)
    assert path.read_bytes() == before
    assert report["evaluation_runs"] == 1
    assert report["runs"][0]["data_parameters"] == {"dataset": "hcrl_ch"}
    assert "0.987654321" not in json.dumps(report)
    assert "do-not-read" not in json.dumps(report)


def test_exact_hash_and_directory_evidence_stay_distinct_without_approval(tmp_path):
    root = tmp_path / "cache"
    split = root / "cross_vehicle" / "prepared"
    split.mkdir(parents=True)
    (split / "split_manifest.json").write_text(
        json.dumps(
            dict(
                source_manifests={
                    "set_01": dict(
                        recordings=[
                            dict(
                                source_file="train/a.csv",
                                sha256="a" * 64,
                                split="train",
                            )
                        ]
                    )
                },
                target_set="set_02",
                target_files=["test/target.csv"],
            )
        )
    )
    metadata = root / "set_02" / "old"
    metadata.mkdir(parents=True)
    (metadata / "cache_metadata.json").write_text(
        json.dumps(dict(splits=dict(test=dict(source_dirs=["test"]))))
    )
    # A tensor is deliberately unreadable; only JSON metadata is relevant.
    (metadata / "data_test.pt").write_text("must not deserialize")
    cache = inspect_cache(root)
    inventory = dict(
        records=[
            dict(path="renamed/source.csv", aliases=[], sha256="a" * 64, status="used"),
            dict(
                path="set_02/test/target.csv",
                aliases=[],
                sha256="b" * 64,
                status="pending",
            ),
            dict(path="new/unseen.csv", aliases=[], sha256="c" * 64, status="pending"),
        ]
    )
    result = project_inventory(inventory, cache)
    source, target, unseen = result["records"]
    assert source["historical_exact_input_declarations"]
    assert not target["historical_exact_input_declarations"]
    assert target["historical_path_input_declarations"]
    assert target["historical_directory_preparation"]
    assert not unseen["historical_path_input_declarations"]
    for record in result["records"]:
        assert not record["approved_for_evaluation"]
        assert not record["untouched_certified"]
        assert not record["historical_file_scoring_confirmed"]
    assert [r["status"] for r in result["records"]] == ["used", "pending", "pending"]
