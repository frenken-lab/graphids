from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.slurm])]
)
def test_phase_metrics_count_windows_chunks_and_isolate_phase_lifetimes(
    tmp_path, monkeypatch, device
):
    """Deferred counters preserve masks across devices, phase changes, and failures."""
    from graphids.callbacks import MLflowSystemMetricsCallback
    from graphids.data.events import EventStreamWindows
    from tests.event_fixtures import event_record

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _, events = event_record(tmp_path)
    callback = MLflowSystemMetricsCallback(phase_output=tmp_path / "phase_metrics.json")
    monkeypatch.setattr(callback, "_sample_gpu", lambda: None)
    callback._begin_phase("train")
    callback._batch_phase(EventStreamWindows([events], 2, 1, 8192)[0].to(device))
    batch = events.batch(0, 6)
    batch.scored[:2] = False
    expected_seconds = float(batch.times[:, 1][batch.scored].sum())
    batch.times.requires_grad_()
    callback._batch_phase(batch)  # CPU chunk can join a CUDA window's phase.
    callback._begin_phase("validation")  # Flush the previous phase.
    assert callback.phase_summaries[-1]["scored_events"] == 10
    assert callback.phase_summaries[-1]["scored_seconds"] == pytest.approx(
        0.02 + expected_seconds
    )
    callback._batch_phase(batch.to(device))
    batch.scored[:] = False  # Counters must not retain aliases to the source mask.
    callback._end_phase()
    assert callback.phase_summaries[-1]["scored_events"] == 4
    assert callback.phase_summaries[-1]["scored_seconds"] == pytest.approx(
        expected_seconds
    )
    batch.times.sum().backward()
    torch.testing.assert_close(batch.times.grad, torch.ones_like(batch.times))

    callback._begin_phase("failed")
    callback._batch_phase(events.batch(0, 6).to(device))
    callback.on_exception(None, None, RuntimeError("interrupted"))
    assert callback._phase is None
    callback._begin_phase("empty")
    callback._end_phase()
    assert [row["phase"] for row in callback.phase_summaries] == [
        "train",
        "validation",
        "empty",
    ]
    assert callback.phase_summaries[-1]["scored_events"] == 0
    assert callback.phase_summaries[-1]["scored_seconds"] == 0.0
    assert isinstance(callback.phase_summaries[-1]["scored_seconds"], float)
    callback.on_fit_end(SimpleNamespace(global_step=7), None)
    saved = json.loads(callback.phase_output.read_text())
    assert saved == callback.phase_summaries
    assert saved[-1]["phase"] == "fit_complete"
    assert saved[-1]["optimizer_steps"] == 7


@pytest.mark.slurm
def test_last_checkpoint_advances_when_validation_score_stops_improving(tmp_path):
    save_on_train_epoch_end = False
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader

    from graphids._fs import file_hash
    from graphids.callbacks import Sha256ModelCheckpoint

    class Plateau(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def training_step(self, batch, batch_idx):
            return self.weight.square()

        def validation_step(self, batch, batch_idx):
            self.log("score", 1.0)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    model = Plateau()
    checkpoint = Sha256ModelCheckpoint(
        dirpath=tmp_path / "checkpoints",
        monitor="score",
        mode="max",
        save_top_k=1,
        save_last=True,
        save_on_train_epoch_end=save_on_train_epoch_end,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        callbacks=[checkpoint],
        default_root_dir=tmp_path,
    )
    data = DataLoader(torch.ones(1, 1), batch_size=1)
    trainer.fit(model, train_dataloaders=data, val_dataloaders=data)
    last = torch.load(checkpoint.last_model_path, weights_only=False)
    best = torch.load(checkpoint.best_model_path, weights_only=False)
    assert last["epoch"] == 2 and last["global_step"] == 3
    assert best["epoch"] == 0
    torch.testing.assert_close(
        last["state_dict"]["weight"], model.weight, rtol=0, atol=0
    )
    path = tmp_path / "checkpoints/last.ckpt"
    assert path.with_suffix(".ckpt.sha256").read_text().strip() == file_hash(path)
