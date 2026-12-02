"""Independent objectives preserve inactive parameters and skip empty updates."""

import json

import lightning.pytorch as pl
import pytest
import torch

from graphids.callbacks import ObjectiveGradientLogger, Sha256ModelCheckpoint
from graphids.exp.config import ExperimentConfig, RunPayload
from graphids.exp.run import trainer_components
from graphids.models.config import EventGraphMambaConfig
from tests.event_fixtures import event_record, model, schedule_dm


@pytest.mark.parametrize("classification,payload", [(1, 0), (0, 1), (1, 1)])
def test_disabled_private_heads_receive_no_adamw_updates(
    tmp_path, classification, payload
):
    _, events = event_record(tmp_path, normal=True)
    batch = events.batch(0, events.count)
    net = model(classification_weight=classification, payload_weight=payload)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    optimizer = net.configure_optimizers()
    loss, _ = net.losses(net(batch), batch)
    loss.backward()
    optimizer.step()
    for name, parameter in net.named_parameters():
        inactive = (name.startswith("payload_head.") and not payload) or (
            name.startswith(("query.", "key.", "value.", "graph_", "classifier."))
            and not classification
        )
        if inactive:
            assert parameter.grad is None
            assert parameter not in optimizer.state
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert any(
        not torch.equal(parameter, before[name])
        for name, parameter in net.named_parameters()
        if name.startswith("temporal.")
    )


def test_objectives_validate_and_legacy_checkpoint_defaults_restore():
    for weights in [
        dict(classification_weight=0, payload_weight=0),
        dict(classification_weight=float("nan")),
        dict(classification_weight=-1),
    ]:
        with pytest.raises(ValueError):
            EventGraphMambaConfig(**weights)
    net = model()
    legacy = dict(net.hparams)
    legacy.pop("classification_weight")
    net.on_load_checkpoint(
        dict(
            event_input_contract=dict(
                schema_version=1,
                source_manifest_digest="source",
                epoch_boundary=True,
                model_config=legacy,
            )
        )
    )
    assert net.hparams.classification_weight == 1


def test_independent_presets_select_trained_heads_and_disable_extra_checkpoint():
    for name, classification, payload, metric in [
        ("classification", 1, 0, "classification"),
        ("payload", 0, 1, "payload"),
    ]:
        cfg = ExperimentConfig.from_yaml(
            f"configs/experiments/graph_mamba_events_{name}_only.yml"
        )
        weights = EventGraphMambaConfig.model_validate(cfg.config["model"])
        assert (weights.classification_weight, weights.payload_weight) == (
            classification,
            payload,
        )
        callbacks = trainer_components(RunPayload(**cfg.config))["callbacks"]
        checkpoints = [c for c in callbacks if isinstance(c, Sha256ModelCheckpoint)]
        assert len(checkpoints) == 1
        assert checkpoints[0].monitor == f"val/{metric}_frame_ap"


@pytest.mark.slurm
@pytest.mark.parametrize(
    "backend", ["reference", pytest.param("official", marks=pytest.mark.gpu)]
)
def test_payload_only_skips_empty_windows_and_resumes_exactly(tmp_path, backend):
    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    dm = schedule_dm(tmp_path)

    class CheckEmptyWindows(pl.Callback):
        empty = 0

        def on_train_batch_start(self, trainer, net, batch, batch_idx):
            self.before = {k: t.clone() for k, t in net.state_dict().items()}
            self.steps = trainer.global_step

        def on_train_batch_end(self, trainer, net, outputs, batch, batch_idx):
            if batch.payload_targets == 0:
                self.empty += 1
                assert trainer.global_step == self.steps
                for k, t in net.state_dict().items():
                    torch.testing.assert_close(t, self.before[k], rtol=0, atol=0)

    def fit(name, epochs, checkpoint=None):
        net = model(backend, classification_weight=0)
        observer = ObjectiveGradientLogger(every_n_steps=1)
        check = CheckEmptyWindows()
        trainer = pl.Trainer(
            accelerator="gpu" if backend == "official" else "cpu",
            devices=1,
            max_epochs=epochs,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            callbacks=[observer, check],
            default_root_dir=tmp_path / name,
        )
        trainer.fit(net, datamodule=dm, ckpt_path=checkpoint)
        assert check.empty > 0
        rows = [
            json.loads(x)
            for x in (tmp_path / name / ".graphids/objective-gradients.jsonl")
            .read_text()
            .splitlines()
        ]
        assert sum(r["optimizer_update"] for r in rows) == trainer.global_step - (
            0 if checkpoint is None else one.global_step
        )
        assert all(
            r["global_norm_before_clipping"] == 0
            for r in rows
            if not r["optimizer_update"]
        )
        assert net._epoch_complete and not net._training_states
        return net, trainer

    continuous, full = fit("full", 2)
    _, one = fit("one", 1)
    checkpoint = tmp_path / "one.ckpt"
    one.save_checkpoint(checkpoint)
    resumed, resumed_trainer = fit("resumed", 2, checkpoint)
    assert full.global_step == resumed_trainer.global_step
    for key, tensor in continuous.state_dict().items():
        torch.testing.assert_close(
            tensor,
            resumed.state_dict()[key],
            rtol=1e-4 if backend == "official" else 0,
            atol=1e-6 if backend == "official" else 0,
        )
