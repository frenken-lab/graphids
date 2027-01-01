import csv
from types import SimpleNamespace

import numpy as np

from graphids._fs import file_hash
from graphids.data.context import previous_rows
from graphids.data.recordings import Recording


def write_record(
    tmp_path,
    *,
    key="capture",
    vehicle="v",
    role="train_query",
    normal=False,
    rows=None,
    session=None,
):
    path = tmp_path / f"{key}.csv"
    rows = rows or [
        (0.0, "A", "00", 0),
        (0.01, "A", "01", 0),
        (0.03, "B", "02", 1),
        (0.04, "A", "03", 0),
    ]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "arbitration_id", "data_field", "attack"])
        writer.writerows(rows)
    return Recording(
        key,
        "set_01",
        vehicle,
        session or key,
        str(path),
        file_hash(path),
        role,
        verified_normal=normal,
        payload_length_verified=True,
        labels_verified=True,
    )


def event_record(
    tmp_path, *, key="frames", normal=False, role="train_query", local_context=False
):
    """A tiny recording with tied clocks, repeated IDs, and varying payloads."""
    from graphids.data.events import EventRecording, materialize_events

    rec = write_record(
        tmp_path,
        key=key,
        normal=normal,
        role=role,
        rows=[
            (100.0, "0C9", "00010203040506", 0),
            (100.001, "0C9", "FFFFFFFFFFFFFF", 0 if normal else 1),
            (100.001, "0C9", "00010203040506", 0),
            (100.009, "1F5", "00", 0),
            (100.01, "0C9", "00010203040506", 0),
            (100.02, "1F5", "", 0),
        ],
    )
    return rec, EventRecording(
        materialize_events(rec, tmp_path / "cache"), local_context=local_context
    )


def model(backend="reference", **kwargs):
    """A reproducible small model for CPU and official-backend comparisons."""
    import torch

    from graphids.models.event_graph_mamba import EventGraphMamba

    torch.manual_seed(42)
    kwargs = dict(schema_version=1, use_id_gap=False) | kwargs
    return EventGraphMamba(
        width=8,
        layers=2,
        d_state=3,
        d_conv=3,
        expand=1,
        dropout=kwargs.pop("dropout", 0),
        backend=backend,
        **kwargs,
    )


def frozen_payload_profiles():
    """Hand-counted sparse tables for the serial payload oracle's three logs.

    V has ID 10 first bytes 0,1,0,2,0 then a reset log 7,1; its second
    bytes are 4,5,4 with only the 5->4 transition observed. ID 11 has 9.
    B has ID 10 first bytes 255,255,254. Counts are literals, never fitted.
    """
    tables = {
        "v": dict(
            marginal_keys=[20480, 20481, 20482, 20487, 20740, 20741, 22537],
            marginal_counts=[3, 2, 1, 1, 2, 1, 1],
            position_keys=[80, 81, 88],
            position_counts=[7, 3, 1],
            transition_keys=[5242881, 5242882, 5243136, 5243392, 5244673, 5309700],
            transition_counts=[1, 1, 1, 1, 1, 1],
            context_keys=[20480, 20481, 20482, 20487, 20741],
            context_counts=[2, 1, 1, 1, 1],
        ),
        "b": dict(
            marginal_keys=[20734, 20735],
            marginal_counts=[1, 2],
            position_keys=[80],
            position_counts=[3],
            transition_keys=[5308414, 5308415],
            transition_counts=[1, 1],
            context_keys=[20735],
            context_counts=[2],
        ),
    }
    return {
        vehicle: {
            name: np.array(values, dtype=np.int64) for name, values in table.items()
        }
        for vehicle, table in tables.items()
    }


def frozen_timing_profiles():
    """Explicit vehicle-local tables; scoring tests never construct them by fitting."""
    return {
        "v": dict(
            ids=[10],
            timing_ids=[10],
            timing_statistics=[[1, 0, 1, 10] for _ in range(3)],
        ),
        "b": dict(
            ids=[10, 11],
            timing_ids=[10],
            timing_statistics=[[20, 0, 1, 200] for _ in range(3)],
        ),
    }


def source_dm(tmp_path, *, representation_cfg=None, train_rows=None):
    """Reviewed source fixtures with an inaccessible reserved target recording."""
    import json
    from dataclasses import asdict, replace

    from graphids.data.events import CANEventDataModule
    from graphids.data.recordings import CANRecordingManifest

    if train_rows is None:
        train, _ = event_record(tmp_path, key="train", normal=True)
    else:
        train = write_record(tmp_path, key="train", normal=True, rows=train_rows)
    val, _ = event_record(tmp_path, key="validation", role="val_query")
    # Distinct content/provenance, independent source sessions.
    path = tmp_path / "manifest.json"
    # A reserved target path must never be opened by the event path.
    target = replace(
        val,
        key="reserved",
        vehicle="target",
        session="reserved",
        role="target_attack_test",
        path="/nonexistent/reserved.csv",
        sha256="f" * 64,
    )
    manifest = CANRecordingManifest((train, val, target), provenance_reviewed=True)
    path.write_text(json.dumps(asdict(manifest)))
    dm = CANEventDataModule(
        manifest_path=str(path),
        datasets=["set_01"],
        cache_root=str(tmp_path / "cache"),
        chunk_events=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        representation_cfg=representation_cfg,
    )
    dm.setup()
    assert len(dm.event_recordings) == 2
    assert all(not r.role.startswith("target") for r in dm.manifest.records)
    return dm


def detection_bundle(tmp_path, *, backend="reference", parallel=False, additive=False):
    """Untrained tiny checkpoint and explicitly synthetic approved assessment."""
    import json
    from copy import deepcopy
    from dataclasses import asdict

    import lightning.pytorch as pl
    import torch

    from graphids._fs import atomic_write_json
    from graphids.artifacts import link
    from graphids.data.representation import CANEventRepresentationConfig
    from graphids.detection.policy import Policy

    parallel = parallel or additive
    dm = source_dm(
        tmp_path, representation_cfg=CANEventRepresentationConfig(schema_version=2)
    )
    net = model(
        backend,
        schema_version=2,
        use_id_gap=True,
        timing_min_support=1,
        payload_weight=0,
        execution_mode="classifier_only",
    )
    net.prepare_from_datamodule(dm)
    saved = dict(
        state_dict=net.state_dict(),
        hyper_parameters=dict(net.hparams),
        epoch=0,
        global_step=0,
        **{"pytorch-lightning_version": pl.__version__},
    )
    net.on_save_checkpoint(saved)
    checkpoint = tmp_path / "tiny.ckpt"
    torch.save(saved, checkpoint)
    config = tmp_path / "configuration.yml"
    config.write_text("# Synthetic fixture, not a training-quality result.\n")
    source = tmp_path / "source-manifest.json"
    atomic_write_json(source, asdict(dm.manifest), allow_nan=False)
    # Authored frozen controls, independent of the model's training-only timing fit.
    # Parallel fixtures deliberately leave ID 501 out of the legacy gap table.
    timing = {
        "v": dict(
            recordings=["train"],
            rows=6,
            ids=[201, 501],
            timing_ids=[201] if parallel else [201, 501],
            timing_statistics=[[0.001, 0, 1, 0.1] for _ in range(3)]
            + ([] if parallel else [[0.01, 0, 1, 1]]),
        )
    }
    directory = tmp_path / "profiles"
    directory.mkdir()
    payload = directory / "payload.npz"
    # Fixed first-byte counts; variable-length scoring has its own serial oracle.
    table = dict(
        marginal_keys=[411648, 411903, 1026048],
        marginal_counts=[3, 1, 1],
        position_keys=[1608, 4008],
        position_counts=[4, 1],
        transition_keys=[105381888, 105382143, 105447168],
        transition_counts=[1, 1, 1],
        context_keys=[411648, 411903],
        context_counts=[2, 1],
    )
    np.savez_compressed(
        payload,
        **{name: np.array(values, dtype=np.int64) for name, values in table.items()},
    )
    index = directory / "profiles.json"
    atomic_write_json(
        index,
        dict(timing=timing, payload={"v": dict(artifact=link(payload))}),
        allow_nan=False,
    )
    profiles = link(index)
    system = dict(
        schema_version=1,
        stage="source_diagnostic",
        classifier=link(checkpoint)
        | dict(configuration=link(config), source_manifest_digest=dm.manifest.digest),
        neural={},
        profiles=profiles,
        source_manifest=link(source),
        source_manifest_digest=dm.manifest.digest,
        policy=asdict(Policy(classifier_threshold=0.5, novelty=True)),
        comparisons=dict(
            classifier=asdict(Policy(classifier_threshold=0.5)),
            classifier_novelty=asdict(Policy(classifier_threshold=0.5, novelty=True)),
        ),
        inputs=[],
    )
    if parallel:
        from graphids.detection.parallel import ParallelGapSpec

        extended = deepcopy(timing)
        extended["v"]["timing_ids"] = [201, 501]
        extended["v"]["timing_statistics"].append([0.01, 0, 1, 1])
        extension = tmp_path / "extended-timing.json"
        atomic_write_json(extension, extended, allow_nan=False)
        spec = ParallelGapSpec(
            extended_profiles=link(extension),
            added_ids={"v": [501]},
            legacy_threshold=1,
            missing_threshold=1,
        )
        system.update(
            schema_version=2,
            stage="source_candidate",
            policy=asdict(
                Policy(
                    classifier_threshold=0.5,
                    novelty=True,
                    specialist="gap_parallel",
                    specialist_threshold=1,
                )
            ),
            parallel_gap=spec.model_dump(mode="json"),
        )
        system["comparisons"]["legacy_gap"] = asdict(
            Policy(
                classifier_threshold=0.5,
                novelty=True,
                specialist="gap",
                specialist_threshold=1,
            )
        )
        if additive:
            from dataclasses import replace

            base = Policy(
                novelty=True,
                specialist="gap",
                fraction=0.25,
                classifier_threshold=0.5,
                specialist_threshold=1,
            )
            system.update(
                schema_version=3,
                base_policy=asdict(base),
                policy=asdict(
                    replace(base, specialist="gap_additive", specialist_threshold=1)
                ),
            )
            system["comparisons"]["original_gap"] = asdict(base)
    path = tmp_path / "system.json"
    atomic_write_json(path, system, allow_nan=False)
    review = tmp_path / "review.txt"
    review.write_text("Synthetic independent acquisition review for a test fixture.\n")
    entries = []
    for key, role, normal, clock in (
        ("calibration", "calibration", True, 1000),
        ("evaluation", "evaluation", False, 2000),
    ):
        rows = [
            (clock, "0C9", "00", 0),
            (clock + 0.01, "0C9", "FF", 0 if normal else 1),
            (clock + 0.02, "1F5", "01", 0),
        ]
        if parallel:
            rows.append((clock + 0.03, "1F5", "02", 0))
        rec = write_record(
            tmp_path,
            key=key,
            role="target_calibration" if normal else "target_attack_test",
            normal=normal,
            rows=rows,
        )
        entries.append(
            dict(
                recording=asdict(rec),
                family="normal" if normal else "spoofing",
                modality="normal" if normal else "injection",
                role=role,
                relationship="known_vehicle",
                acquisition_groups=[key],
                approved=True,
                ingestion_reviewed=True,
                prior_use_disclosed=True,
                untouched=True,
            )
        )
    roster = dict(
        schema_version=1,
        source_manifest_digest=dm.manifest.digest,
        reviewer="synthetic reviewer",
        review_evidence=[link(review)],
        source_groups={r.key: [f"source-{r.session}"] for r in dm.manifest.records},
        records=entries,
    )
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps(roster))
    return net, dm, path, roster_path


def schedule_dm(tmp_path):
    """Distinct normal/attack training streams for scheduling and resume checks."""
    from graphids.data.events import EventRecording, materialize_events
    from graphids.data.recordings import CANRecordingManifest

    dm = source_dm(tmp_path)
    attack = write_record(tmp_path, key="attack-training")
    dm.manifest = CANRecordingManifest(
        (*dm.manifest.records, attack), provenance_reviewed=True
    )
    dm.manifest.validate(verify_files=True)
    dm.event_recordings[attack.key] = EventRecording(
        materialize_events(attack, dm.cache_root)
    )
    dm.effective_batch_events = 4
    return dm


def comparison_fixture(tmp_path):
    """Two-vehicle, two-role source cohort and an inaccessible reserved target."""
    import json
    from dataclasses import asdict, replace

    from graphids.comparison.study import SharedComparisonConfig
    from graphids.data.events import materialize_events
    from graphids.data.recordings import CANRecordingManifest

    records = []
    for vehicle_index, vehicle in enumerate(("v1", "v2")):
        for role_index, role in enumerate(("train_query", "val_query")):
            for normal in (False, True):
                offset = 10 * (vehicle_index * 4 + role_index * 2 + int(normal))
                rows = [
                    (offset + i * 0.01, "A", f"{i:02X}", 0 if normal else i % 2)
                    for i in range(8)
                ]
                rec = write_record(
                    tmp_path,
                    key=f"{vehicle}-{role}-{normal}",
                    vehicle=vehicle,
                    role=role,
                    normal=normal,
                    rows=rows,
                )
                records.append(rec)
                materialize_events(rec, tmp_path / "cache")
    target = replace(
        records[0],
        key="reserved",
        vehicle="target",
        role="target_attack_test",
        path="/inaccessible/reserved.csv",
        sha256="e" * 64,
    )
    manifest = asdict(
        CANRecordingManifest(tuple([*records, target]), provenance_reviewed=True)
    )
    manifest["attack_families"] = {
        r.key: "normal" if r.verified_normal else "spoofing" for r in records
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg = SharedComparisonConfig(
        source_manifest=str(path),
        cache_root=str(tmp_path / "cache"),
        datasets=["set_01"],
        corpus_by_dataset={"set_01": "synthetic"},
        epochs=2,
        chunk_events=2,
        effective_batch_events=4,
        width=8,
        layers=1,
        graph_backend="reference",
        methods=["histogram", "gru", "graph_mamba", "graph_mamba_no_graph"],
        tree_iterations=3,
        timing_min_support=1,
    )
    config = tmp_path / "config.json"
    config.write_text(cfg.model_dump_json())
    return config


def synthetic_events(
    key,
    ids,
    values,
    *,
    role="train_query",
    normal=False,
    vehicle="v",
    labels=None,
    lengths=None,
):
    n = len(ids)
    payload = np.zeros((n, 8), dtype=np.uint8)
    payload[:, 0] = values
    return SimpleNamespace(
        recording=SimpleNamespace(
            key=key,
            role=role,
            vehicle=vehicle,
            verified_normal=normal,
            payload_length_verified=True,
            labels_verified=True,
            sha256="a" * 64,
        ),
        count=n,
        digest=f"digest-{key}",
        previous_rows=previous_rows(np.array(ids)),
        arrays=dict(
            ids=np.array(ids),
            times=np.arange(n, dtype=float),
            payload=payload,
            lengths=np.array(lengths if lengths is not None else [1] * n),
            labels=np.array(labels if labels is not None else [0] * n),
        ),
    )


def context_model(dm, **options):
    import torch

    from graphids.models.event_graph_mamba import EventGraphMamba

    torch.manual_seed(42)
    kwargs = dict(
        width=8,
        layers=2,
        d_state=3,
        d_conv=3,
        expand=1,
        dropout=0,
        backend="reference",
        schema_version=2,
        use_id_gap=True,
        timing_min_support=2,
    )
    kwargs.update(options)
    net = EventGraphMamba(**kwargs)
    net.prepare_from_datamodule(dm)
    return net
