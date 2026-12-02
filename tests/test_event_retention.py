"""Score retention preserves training and the public completeness report."""

import json

import lightning.pytorch as pl
import pytest
import torch

from graphids.callbacks import RetainSelectedEventScores
from scripts.event_suite_report import summarize_run
from tests.event_fixtures import model, source_dm


@pytest.mark.slurm
@pytest.mark.parametrize(
    "backend", ["reference", pytest.param("official", marks=pytest.mark.gpu)]
)
def test_retention_preserves_learning_scores_metrics_optimizer_and_rng(
    tmp_path, backend
):
    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    dm = source_dm(tmp_path)

    def fit(name, selected):
        net = model(backend, learning_rate=0)
        trainer = pl.Trainer(
            accelerator="gpu" if backend == "official" else "cpu",
            devices=1,
            max_epochs=4,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            num_sanity_val_steps=1,
            callbacks=[RetainSelectedEventScores()] if selected else [],
            default_root_dir=tmp_path / name,
        )
        trainer.fit(net, datamodule=dm)
        return net, trainer, torch.get_rng_state()

    all_epochs, retained = fit("all", False), fit("retained", True)
    for name, value in all_epochs[0].state_dict().items():
        torch.testing.assert_close(
            value, retained[0].state_dict()[name], rtol=0, atol=0
        )
    torch.testing.assert_close(all_epochs[2], retained[2], rtol=0, atol=0)
    for left, right in zip(
        all_epochs[1].optimizers[0].state.values(),
        retained[1].optimizers[0].state.values(),
        strict=True,
    ):
        for key in left:
            torch.testing.assert_close(
                left[key],
                right[key],
                rtol=1e-4 if backend == "official" else 0,
                atol=1e-6 if backend == "official" else 0,
            )
    for epoch in range(4):
        relative = f"artifacts/val-events-epoch{epoch:04d}"
        a, b = tmp_path / "all" / relative, tmp_path / "retained" / relative
        ia, ib = (json.loads((p / "index.json").read_text()) for p in (a, b))
        assert (
            ia["metrics"] == ib["metrics"] and ia["by_recording"] == ib["by_recording"]
        )
        if epoch in (0, 3):
            assert (a / "scores.bin").read_bytes() == (b / "scores.bin").read_bytes()
        else:
            assert not (b / "scores.bin").exists()
    run = tmp_path / "retained"
    (run / ".graphids").mkdir(exist_ok=True)
    (run / ".graphids/manifest.json").write_text(json.dumps(dict(status="finished")))
    report = summarize_run(dict(config=dict(model={}, trainer=dict(max_epochs=4))), run)
    assert report["status"] == "complete" and report["completed_epochs"] == 4
    assert report["best"]["epoch"] == 0 and report["final"]["epoch"] == 3
