"""Vehicle-local timing fits, causal streams, fallbacks and checkpoint identity."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from graphids.data.context import fit_timing_statistics, fit_vehicle_timing_statistics
from graphids.data.events import CANEventDataModule
from graphids.data.recordings import CANRecordingManifest
from graphids.data.representation import CANEventRepresentationConfig
from graphids.models.config import EventGraphMambaConfig
from graphids.models.event_graph_mamba import EventGraphMamba
from tests.event_fixtures import write_record
from tests.event_reference import serial_loss, serial_scan
from tests.test_event_context import context_model


def vehicle_dm(tmp_path):
    records = []
    for vehicle, times, ids in (
        ("a", [0, 0.01, 0.023, 0.033, 0.044, 0.055], ["A", "A", "A", "A", "B", "A"]),
        ("b", [0, 0.1, 0.2, 0.31, 0.44, 0.6], ["A", "A", "B", "A", "B", "B"]),
    ):
        records.append(
            write_record(
                tmp_path,
                key=f"train-{vehicle}",
                vehicle=vehicle,
                normal=True,
                rows=[
                    (t, i, f"{j:02X}", 0)
                    for j, (t, i) in enumerate(zip(times, ids, strict=True))
                ],
            )
        )
        records.append(
            write_record(
                tmp_path,
                key=f"val-{vehicle}",
                vehicle=vehicle,
                role="val_query",
                rows=[
                    (t, i, p, label)
                    for t, i, p, label in zip(
                        [10, 10.001, 10.002, 10.003, 10.004, 10.005],
                        ["A", "A", "B", "A", "A", "B"],
                        ["01", "FF", "00", "02", "", "03"]
                        if vehicle == "a"
                        else ["02", "FE", "01", "03", "", "04"],
                        [0, 1, 0, None, 0, 1],
                        strict=True,
                    )
                ],
            )
        )
    records.append(
        replace(
            records[1],
            key="reserved",
            vehicle="target",
            session="reserved",
            role="target_attack_test",
            path="/nonexistent/reserved.csv",
            sha256="f" * 64,
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            asdict(CANRecordingManifest(tuple(records), provenance_reviewed=True))
        )
    )
    dm = CANEventDataModule(
        manifest_path=str(manifest),
        datasets=["set_01"],
        cache_root=str(tmp_path / "cache"),
        representation_cfg=CANEventRepresentationConfig(schema_version=2),
        chunk_events=2,
        num_workers=0,
        pin_memory=False,
    )
    dm.setup()
    return dm


def scoped_model(dm, **kwargs):
    return context_model(dm, schema_version=3, timing_scope="vehicle", **kwargs)


def test_fits_are_training_only_vehicle_local_and_keep_sparse_id_fallback(tmp_path):
    dm = vehicle_dm(tmp_path)
    trusted = list(dm.event_recordings.values())
    ignored = [
        SimpleNamespace(recording=SimpleNamespace(role=role, verified_normal=normal))
        for role, normal in (
            ("val_query", True),
            ("train_query", False),
            ("target_reference", True),
        )
    ]
    names, keys, stats, fallbacks = fit_vehicle_timing_statistics(
        [*ignored, *trusted], min_support=2
    )
    assert names == ("a", "b")
    assert keys.tolist() == [0xA, 2**29 + 0xA, 2**29 + 0xB]
    for index, vehicle in enumerate(names):
        ids, expected = fit_timing_statistics(
            [dm.event_recordings[f"train-{vehicle}"]], min_support=2
        )
        np.testing.assert_array_equal(stats[(keys // 2**29) == index], expected[2:])
        np.testing.assert_array_equal(fallbacks[index], expected[1])
    with pytest.raises(ValueError, match="verified-normal"):
        fit_vehicle_timing_statistics(ignored)


def test_scoped_features_match_serial_gaps_and_do_not_encode_metadata(tmp_path):
    dm = vehicle_dm(tmp_path)
    net = scoped_model(dm)
    for vehicle in ("a", "b"):
        record = dm.event_recordings[f"val-{vehicle}"]
        batch = record.batch(0, 6)
        ids, stats = fit_timing_statistics(
            [dm.event_recordings[f"train-{vehicle}"]], min_support=2
        )
        latest, expected = {}, []
        for can_id, time in zip(
            record.arrays["ids"], record.arrays["times"], strict=True
        ):
            seen = can_id in latest
            supported = seen and can_id in ids
            selected = stats[list(ids).index(can_id) + 2] if supported else stats[1]
            scale, center, spread, clip = selected
            gap = time - latest[can_id] if seen else 0
            normalized = (
                (np.log1p(min(gap, clip) / scale) - center) / spread if seen else 0
            )
            expected.append([normalized, supported, not seen])
            latest[can_id] = time
        torch.testing.assert_close(
            net._id_gap_features(batch),
            torch.tensor(expected, dtype=torch.float32),
            rtol=1e-5,
            atol=1e-6,
        )
        fields, header = net.fields(batch)
        assert fields.shape == (6, 51) and header.shape == (6, 35)
        changed = replace(
            batch, recording="unrelated", labels=1 - batch.labels, verified_normal=True
        )
        torch.testing.assert_close(net.fields(changed)[0], fields, rtol=0, atol=0)
        assert (
            batch.slice(0, 2).vehicle == vehicle and batch.to("cpu").vehicle == vehicle
        )
    assert not torch.allclose(
        net._id_gap_features(dm.event_recordings["val-a"].batch(0, 6)),
        net._id_gap_features(dm.event_recordings["val-b"].batch(0, 6)),
    )


def test_unknown_vehicle_uses_exact_original_pooled_path_and_missing_metadata_fails(
    tmp_path,
):
    dm = vehicle_dm(tmp_path)
    net, pooled = scoped_model(dm), context_model(dm)
    batch = dm.event_recordings["val-a"].batch(0, 6)
    unknown = replace(batch, vehicle="unprofiled")
    torch.testing.assert_close(
        net.fields(unknown)[0], pooled.fields(unknown)[0], rtol=0, atol=0
    )
    for name, value in pooled(unknown).items():
        torch.testing.assert_close(net(unknown)[name], value, rtol=0, atol=0)
    # Vehicle a has no fitted B table. It cannot borrow b's table on a known vehicle.
    assert net._id_gap_features(batch)[-1, 1] == 0
    assert net._id_gap_features(unknown)[-1, 1] == 1
    with pytest.raises(ValueError, match="batch.vehicle"):
        net.fields(replace(batch, vehicle=""))
    assert sum(p.numel() for p in net.parameters()) == sum(
        p.numel() for p in pooled.parameters()
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.slurm])]
)
def test_mixed_vehicle_scan_states_gradients_and_chunk_streams_match_serial(
    tmp_path, device
):
    dm = vehicle_dm(tmp_path)
    net = (
        scoped_model(dm, backend="official" if device == "cuda" else "reference")
        .to(device)
        .eval()
    )
    oracle = deepcopy(net)
    records = [dm.event_recordings[f"val-{v}"] for v in ("a", "b")]
    batches = [r.batch(0, 6).to(device) for r in records]
    actual, states = net.scan(batches)
    expected, serial_states = serial_scan(oracle, batches)
    loss = reference_loss = 0
    for output, ref, state, serial, batch in zip(
        actual, expected, states, serial_states, batches, strict=True
    ):
        for name in output:
            torch.testing.assert_close(output[name], ref[name], rtol=5e-4, atol=5e-5)
        assert state.vehicle == serial.vehicle == batch.vehicle
        torch.testing.assert_close(state.nodes, serial.nodes, rtol=5e-4, atol=5e-5)
        loss += serial_loss(net, output, batch)
        reference_loss += serial_loss(oracle, ref, batch)
    loss.backward()
    reference_loss.backward()
    for (name, p), (_, q) in zip(
        net.named_parameters(), oracle.named_parameters(), strict=True
    ):
        assert p.grad is not None and q.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, rtol=3e-3, atol=3e-4, msg=name)
    for j, record in enumerate(records):
        state, outputs = None, []
        for lo in (0, 2, 4):
            output, state = net.stream(record.batch(lo, lo + 2).to(device), state)
            outputs.append(output)
        for name in actual[j]:
            torch.testing.assert_close(
                torch.cat([o[name] for o in outputs]),
                actual[j][name],
                rtol=5e-4,
                atol=5e-5,
            )
    first = records[0].batch(0, 2).to(device)
    _, state = net.stream(first)
    with pytest.raises(ValueError, match="another vehicle normalizer"):
        net.stream(replace(records[0].batch(2, 4).to(device), vehicle="b"), state)
    altered = replace(batches[0], payload=batches[0].payload.clone())
    altered.payload[2:] ^= 255
    original = net(batches[0])
    changed = net(altered)
    torch.testing.assert_close(
        original["classification_logits"][:2], changed["classification_logits"][:2]
    )
    torch.testing.assert_close(
        original["payload_logits"][:3], changed["payload_logits"][:3]
    )


def test_checkpoint_round_trip_keeps_vocabulary_buffers_and_never_refits(
    tmp_path, monkeypatch
):
    import lightning.pytorch as pl

    import graphids.data.context as context

    dm = vehicle_dm(tmp_path)
    net = scoped_model(dm)
    checkpoint = {}
    net.on_save_checkpoint(checkpoint)
    checkpoint.update(
        state_dict=net.state_dict(),
        hyper_parameters=dict(net.hparams),
        **{"pytorch-lightning_version": pl.__version__},
    )
    path = tmp_path / "scoped.ckpt"
    torch.save(checkpoint, path)
    loaded = EventGraphMamba.load_from_checkpoint(path)

    def no_fit(*args, **kwargs):
        raise AssertionError("checkpoint tried to refit")

    monkeypatch.setattr(context, "fit_timing_statistics", no_fit)
    monkeypatch.setattr(context, "fit_vehicle_timing_statistics", no_fit)
    loaded.prepare_from_datamodule(dm)
    assert loaded._timing_vehicle_lookup == {"a": 0, "b": 1}
    for name, value in net.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)
    for v in ("a", "b"):
        batch = dm.event_recordings[f"val-{v}"].batch(0, 6)
        for name, value in net(batch).items():
            torch.testing.assert_close(loaded(batch)[name], value, rtol=0, atol=0)
    broken = {name: value.clone() for name, value in net.state_dict().items()}
    broken["vehicle_timing_names"] = torch.tensor(list(b'["a","c"]'), dtype=torch.uint8)
    with pytest.raises(ValueError, match="vocabulary differs"):
        loaded.load_state_dict(broken)


@pytest.mark.parametrize("corruption", ["keys", "scale", "vocabulary"])
def test_corrupt_scoped_tables_and_cross_schema_resume_are_rejected(
    tmp_path, corruption
):
    dm = vehicle_dm(tmp_path)
    net = scoped_model(dm)
    broken = {name: value.clone() for name, value in net.state_dict().items()}
    if corruption == "keys":
        broken["vehicle_timing_keys"][0] = -1
    elif corruption == "scale":
        broken["vehicle_timing_fallbacks"][0, 2] = 0
    else:
        broken["vehicle_timing_names"] = torch.tensor(
            list(b'["b","a"]'), dtype=torch.uint8
        )
    with pytest.raises(ValueError, match="invalid fitted vehicle"):
        net.load_state_dict(broken)
    checkpoint = {}
    net.on_save_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="incompatible"):
        context_model(dm).on_load_checkpoint(checkpoint)
    pooled_checkpoint = {}
    context_model(dm).on_save_checkpoint(pooled_checkpoint)
    with pytest.raises(ValueError, match="incompatible"):
        net.on_load_checkpoint(pooled_checkpoint)


def test_schema_and_opt_in_preset_keep_the_selected_default_unchanged():
    from graphids.exp.config import ExperimentConfig

    default = EventGraphMambaConfig()
    assert default.schema_version == 2 and default.timing_scope == "pooled"
    scoped = ExperimentConfig.from_yaml(
        "configs/experiments/graph_mamba_events_vehicle_scope_source.yml"
    )
    assert scoped.config["model"]["schema_version"] == 3
    assert scoped.config["model"]["timing_scope"] == "vehicle"
    assert scoped.representation_cfg.schema_version == 2
    with pytest.raises(ValueError, match="vehicle timing_scope"):
        EventGraphMambaConfig(timing_scope="vehicle")
    with pytest.raises(ValueError, match="vehicle timing_scope"):
        EventGraphMambaConfig(schema_version=3)


def checkpoint_payload(dm, net, path):
    from graphids.exp.config import RunPayload

    return RunPayload(
        model=dict(type="event_graph_mamba", **net.hparams),
        data=dict(
            type="can_event_dm",
            manifest_path=str(dm.manifest_path),
            datasets=dm.datasets,
            cache_root=str(dm.cache_root),
            representation_cfg=dict(kind="can_event", schema_version=2),
            chunk_events=2,
            num_workers=0,
            pin_memory=False,
        ),
        trainer=dict(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
        ),
        ckpt_path=str(path),
    )


@pytest.mark.parametrize("scope", ["pooled", "vehicle"])
def test_public_checkpoint_builder_binds_source_without_refitting(
    tmp_path, monkeypatch, scope
):
    import graphids.data.context as context
    from graphids.exp.run import build_model

    dm = vehicle_dm(tmp_path)
    original = scoped_model(dm) if scope == "vehicle" else context_model(dm)
    checkpoint = dict(state_dict=original.state_dict())
    original.on_save_checkpoint(checkpoint)

    def no_fit(*args, **kwargs):
        raise AssertionError("public checkpoint path refitted normalizers")

    monkeypatch.setattr(context, "fit_timing_statistics", no_fit)
    monkeypatch.setattr(context, "fit_vehicle_timing_statistics", no_fit)
    model = build_model(checkpoint_payload(dm, original, tmp_path / "model.ckpt"), dm)
    assert not len(model.timing_statistics)
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"])
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)


@pytest.mark.slurm
@pytest.mark.parametrize("scope", ["pooled", "vehicle"])
def test_public_lightning_checkpoint_test_never_refits(tmp_path, monkeypatch, scope):
    import lightning.pytorch as pl

    import graphids.data.context as context
    from graphids.exp.config import OutputConfig, RunConfig
    from graphids.exp.run import run_lightning
    from tests.event_fixtures import source_dm

    dm = source_dm(
        tmp_path, representation_cfg=CANEventRepresentationConfig(schema_version=2)
    )
    net = scoped_model(dm) if scope == "vehicle" else context_model(dm)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path / "first",
    )
    trainer.fit(net, datamodule=dm)
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)

    def no_fit(*args, **kwargs):
        raise AssertionError("public checkpoint test refitted normalizers")

    monkeypatch.setattr(context, "fit_timing_statistics", no_fit)
    monkeypatch.setattr(context, "fit_vehicle_timing_statistics", no_fit)
    run = RunConfig(
        name="checkpoint-test",
        stage="test",
        payload=checkpoint_payload(dm, net, path),
        outputs=OutputConfig(run_dir=tmp_path / "public-test"),
    )
    result = run_lightning(run)
    assert result["stage"] == "test"
    assert result["metrics"]["test/classification_frames"] == 6
