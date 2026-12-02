"""EMA preserves live optimization and owns separate resumable evaluation state."""

import json
from copy import deepcopy
from pathlib import Path

import lightning.pytorch as pl
import pytest
import torch

from graphids._fs import file_hash
from graphids.callbacks import RetainSelectedEventScores, Sha256ModelCheckpoint
from graphids.evaluation import iter_score_chunks, prediction_storage_bytes
from graphids.models.config import EventGraphMambaConfig
from graphids.models.ema import ParameterEMA
from tests.event_fixtures import event_record, model, schedule_dm


def test_ema_arithmetic_parameter_ownership_buffers_and_exception_restoration():
    net = model(payload_weight=0, execution_mode="classifier_only")
    net.register_buffer("fitted", torch.tensor([5.0]))
    rng = torch.get_rng_state().clone()
    before = {name: p.detach().clone() for name, p in net.named_parameters()}
    ema = ParameterEMA(net, 0.9)
    assert torch.equal(rng, torch.get_rng_state())
    with torch.no_grad():
        for p in net.parameters():
            p.add_(2)
    ema.update(net)
    for name, value in ema.parameters.items():
        torch.testing.assert_close(value, before[name] * 0.9 + (before[name] + 2) * 0.1)
    assert ema.updates == 1 and "fitted" not in ema.parameters
    live = deepcopy(net.state_dict())
    with pytest.raises(ValueError, match="eval mode"), ema.applied(net):
        pass
    net.eval()
    with pytest.raises(RuntimeError, match="scoring failed"), ema.applied(net):
        torch.testing.assert_close(net.fitted, torch.tensor([5.0]))
        raise RuntimeError("scoring failed")
    for name, value in net.state_dict().items():
        torch.testing.assert_close(value, live[name], rtol=0, atol=0)
    assert set(dict(net.named_parameters())) == set(before)
    for state in (
        None,
        ema.state_dict() | dict(updates=-1),
        ema.state_dict() | dict(decay=0.8),
    ):
        with pytest.raises(ValueError, match="EMA checkpoint"):
            ema.load_state_dict(state)
    state = ema.state_dict()
    name = next(iter(state["parameters"]))
    state["parameters"][name].fill_(float("nan"))
    with pytest.raises(ValueError, match="EMA parameter"):
        ema.load_state_dict(state)


def test_ema_config_storage_and_legacy_default():
    for value in (0, 1, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            EventGraphMambaConfig(
                execution_mode="classifier_only", payload_weight=0, ema_decay=value
            )
    with pytest.raises(ValueError, match="classifier_only"):
        EventGraphMambaConfig(ema_decay=0.99)
    assert EventGraphMambaConfig().ema_decay is None
    config = dict(
        config=dict(
            trainer=dict(max_epochs=100),
            model=dict(payload_weight=0),
            callbacks=dict(
                retain=dict(class_path="graphids.callbacks.RetainSelectedEventScores")
            ),
        )
    )
    base = prediction_storage_bytes(config, 100)
    config["config"]["model"]["ema_decay"] = 0.999
    assert prediction_storage_bytes(config, 100) == 2 * base
    legacy = model(payload_weight=0, execution_mode="classifier_only")
    cfg = dict(legacy.hparams)
    cfg.pop("ema_decay")
    legacy.on_load_checkpoint(
        dict(
            event_input_contract=dict(
                schema_version=1,
                epoch_boundary=True,
                source_manifest_digest="s",
                model_config=cfg,
            )
        )
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.slurm])]
)
def test_ema_test_time_device_move_remains_writable_for_later_training(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    net = torch.nn.Linear(2, 1).eval()
    ema = ParameterEMA(net, 0.9)
    net.to(device)
    with torch.inference_mode(), ema.applied(net):
        assert all(not value.is_inference() for value in ema.parameters.values())
    net.train()
    ema.update(net)
    assert ema.updates == 1


def test_ema_streams_match_separate_shadow_model_without_leaking_state(tmp_path):
    _, events = event_record(tmp_path, normal=True)
    live = model(
        payload_weight=0, execution_mode="classifier_only", ema_decay=0.9
    ).eval()
    shadow = model(payload_weight=0, execution_mode="classifier_only").eval()
    ema = ParameterEMA(live, 0.9)
    with torch.no_grad():
        for p in live.parameters():
            p.add_(0.01)
    ema.update(live)
    shadow.load_state_dict(ema.parameters)
    states = [None, None, None]
    for start, stop in ((0, 3), (3, 6)):
        batch = events.batch(start, stop)
        original, states[0] = live.stream(batch, states[0])
        with ema.applied(live):
            actual, states[1] = live.stream(batch, states[1])
        expected, states[2] = shadow.stream(batch, states[2])
        torch.testing.assert_close(
            actual["classification_logits"],
            expected["classification_logits"],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(states[1].nodes, states[2].nodes, rtol=0, atol=0)
        assert states[0] is not states[1]
        assert not torch.equal(
            original["classification_logits"], actual["classification_logits"]
        )


@pytest.mark.slurm
@pytest.mark.parametrize(
    "backend", ["reference", pytest.param("official", marks=pytest.mark.gpu)]
)
def test_ema_live_parity_resume_dual_checkpoint_selection_and_public_test(
    tmp_path, backend
):
    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    dm = schedule_dm(tmp_path)
    # No-target windows still traverse their recording but cannot advance EMA/Adam.
    attack = dm.event_recordings["attack-training"]
    attack.arrays["labels"] = attack.arrays["labels"].copy()
    attack.arrays["labels"][:] = -1

    def fit(name, epochs, *, enabled=True, checkpoint=None):
        net = model(
            backend,
            payload_weight=0,
            execution_mode="classifier_only",
            dropout=0.1,
            ema_decay=0.9 if enabled else None,
        )
        callbacks = [RetainSelectedEventScores()]
        for variant in (
            (("live", "val"), ("ema", "val_ema")) if enabled else (("live", "val"),)
        ):
            callbacks.append(
                Sha256ModelCheckpoint(
                    dirpath=tmp_path / name / "checkpoints" / variant[0],
                    monitor=f"{variant[1]}/classification_frame_ap",
                    mode="max",
                    save_top_k=1,
                    save_last=True,
                )
            )
        trainer = pl.Trainer(
            accelerator="gpu" if backend == "official" else "cpu",
            devices=1,
            max_epochs=epochs,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=1,
            callbacks=callbacks,
            default_root_dir=tmp_path / name,
        )
        net.prepare_from_datamodule(dm, fit_normalizers=checkpoint is None)
        trainer.fit(net, datamodule=dm, ckpt_path=checkpoint)
        return (
            net,
            trainer,
            torch.get_rng_state().clone(),
            torch.cuda.get_rng_state().clone() if backend == "official" else None,
        )

    plain = fit("plain", 3, enabled=False)
    continuous = fit("continuous", 3)
    _, first, _, _ = fit("first", 1)
    checkpoint = tmp_path / "first/checkpoints/live/last.ckpt"
    resumed = fit("resumed", 3, checkpoint=checkpoint)
    for result in (continuous, resumed):
        net, trainer, rng, cuda_rng = result
        assert trainer.global_step == plain[1].global_step
        assert net._ema.updates == trainer.global_step
        assert net._ema.updates < 3 * trainer.num_training_batches
        assert torch.equal(rng, plain[2])
        if cuda_rng is not None:
            assert torch.equal(cuda_rng, plain[3])
        for name, value in net.state_dict().items():
            torch.testing.assert_close(
                value,
                plain[0].state_dict()[name],
                rtol=1e-4 if backend == "official" else 0,
                atol=1e-6 if backend == "official" else 0,
            )
    for name, value in continuous[0]._ema.parameters.items():
        torch.testing.assert_close(
            value,
            resumed[0]._ema.parameters[name],
            rtol=1e-4 if backend == "official" else 0,
            atol=1e-6 if backend == "official" else 0,
        )
    for left, right in zip(
        plain[1].optimizers[0].state.values(),
        continuous[1].optimizers[0].state.values(),
        strict=True,
    ):
        for key in left:
            torch.testing.assert_close(
                left[key],
                right[key],
                rtol=1e-4 if backend == "official" else 0,
                atol=1e-6 if backend == "official" else 0,
            )
    # Each selector keeps the earliest AP winner in its own prediction namespace.
    for callback in continuous[1].checkpoint_callbacks:
        relative = "ema/" if callback.monitor.startswith("val_ema/") else ""
        indices = [
            json.loads(p.read_text())
            for p in sorted(
                (tmp_path / "continuous/artifacts" / relative).glob(
                    "val-events-epoch*/index.json"
                )
            )
        ]
        best = max(
            range(len(indices)),
            key=lambda i: indices[i]["metrics"]["classification_frame_ap"],
        )
        saved = torch.load(
            callback.best_model_path, map_location="cpu", weights_only=False
        )
        assert saved["epoch"] == best
        assert saved["event_ema_state"]["updates"] == saved["global_step"]
        assert Path(
            callback.best_model_path + ".sha256"
        ).read_text().strip() == file_hash(callback.best_model_path)
        for epoch, index in enumerate(indices):
            path = (
                tmp_path
                / "continuous/artifacts"
                / relative
                / f"val-events-epoch{epoch:04d}/scores.bin"
            )
            assert path.exists() == (epoch in (best, 2))
            if relative == "":
                base = json.loads(
                    (
                        tmp_path
                        / "plain/artifacts"
                        / f"val-events-epoch{epoch:04d}/index.json"
                    ).read_text()
                )
                assert index["metrics"] == base["metrics"]
    # Test loads both variants without fitting or running an optimizer.
    net = model(
        backend,
        payload_weight=0,
        execution_mode="classifier_only",
        dropout=0.1,
        ema_decay=0.9,
    )
    net.prepare_from_datamodule(dm, fit_normalizers=False)
    tester = pl.Trainer(
        accelerator="gpu" if backend == "official" else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path / "tested",
    )
    tester.test(
        net,
        datamodule=dm,
        ckpt_path=continuous[1].checkpoint_callbacks[1].best_model_path,
    )
    assert "test_ema/classification_frame_ap" in tester.callback_metrics
    assert net._ema.updates > 0 and net._ema_stream_state is not net._stream_state
    live_chunks = list(
        iter_score_chunks(next((tmp_path / "tested/artifacts").glob("test-events-*")))
    )
    ema_chunks = list(
        iter_score_chunks(
            next((tmp_path / "tested/artifacts/ema").glob("test-events-*"))
        )
    )
    assert sum(len(v) for _, v in live_chunks) == sum(len(v) for _, v in ema_chunks)
    bad = torch.load(checkpoint, map_location="cpu", weights_only=False)
    missing = deepcopy(bad)
    missing.pop("event_ema_state")
    with pytest.raises(ValueError, match="EMA checkpoint"):
        net.on_load_checkpoint(missing)
    bad["event_ema_state"]["updates"] += 1
    with pytest.raises(ValueError, match="optimizer steps"):
        net.on_load_checkpoint(bad)
    with pytest.raises(ValueError, match="configuration differs"):
        model(
            backend, payload_weight=0, execution_mode="classifier_only", ema_decay=0.8
        ).on_load_checkpoint(
            torch.load(checkpoint, map_location="cpu", weights_only=False)
        )
