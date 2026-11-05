"""Matched temporal schedules preserve source coverage and objective weighting."""

import json
from pathlib import Path

import pytest
import torch

from graphids.data.events import EventStreamWindows
from graphids.models.event_graph_mamba import EventGraphMambaState
from tests.event_fixtures import event_record, model, schedule_dm


@pytest.mark.parametrize("chunk,effective,steps,active", [(2, 4, 6, 4), (4, 8, 4, 2)])
def test_interleaving_preserves_chunks_steps_weights_and_frozen_model_gradients(
    tmp_path, chunk, effective, steps, active
):
    records = [
        event_record(tmp_path, key=f"capture-{i}", normal=i in (1, 2))[1]
        for i in range(4)
    ]
    control = EventStreamWindows(records, chunk, 1, effective)
    treatment = EventStreamWindows(
        records, chunk, 1, effective, training_schedule="interleaved"
    )
    assert len(control) == len(treatment) == steps
    assert sum(control[i].payload_targets > 0 for i in range(steps)) == active
    assert sum(treatment[i].payload_targets > 0 for i in range(steps)) == steps
    from scripts.event_schedule_pair import schedule_audit

    a, b = schedule_audit(control), schedule_audit(treatment)
    assert a["weight_sha256"] == b["weight_sha256"]
    assert a["schedule_sha256"] != b["schedule_sha256"]
    net = model()

    def replay(dataset):
        weights, outputs_by_chunk, states, positions = {}, {}, {}, {}
        net.zero_grad()
        total = 0.0
        for window in dataset:
            denominators = window.loss_denominators or [
                (max(1, window.classification_targets), max(1, window.payload_targets))
            ] * len(window.groups)
            for batches, (nc, npayload) in zip(
                window.groups, denominators, strict=True
            ):
                (batch,) = batches
                assert batch.row_start == positions.get(batch.recording, 0)
                outputs, following = net.scan(
                    batches,
                    [states.get(batch.recording, EventGraphMambaState())],
                    detach=True,
                )
                states[batch.recording] = following[0]
                positions[batch.recording] = following[0].next_row
                sums = net.loss_sums(outputs[0], batch)
                loss = sums[0] / nc + net.hparams.payload_weight * sums[2] / npayload
                loss.backward()
                total += float(loss.detach())
                key = (batch.recording, batch.row_start)
                weights[key] = (len(batch.ids), nc, npayload)
                outputs_by_chunk[key] = {k: v.detach() for k, v in outputs[0].items()}
        assert positions == {r.recording.key: r.count for r in records}
        return (
            weights,
            outputs_by_chunk,
            total,
            {n: p.grad.clone() for n, p in net.named_parameters()},
        )

    a, b = replay(control), replay(treatment)
    assert a[0] == b[0]
    assert a[2] == pytest.approx(b[2])
    for key in a[1]:
        for name in a[1][key]:
            torch.testing.assert_close(a[1][key][name], b[1][key][name], rtol=0, atol=0)
    for name in a[3]:
        torch.testing.assert_close(a[3][name], b[3][name], rtol=1e-5, atol=1e-6)


def test_interleaved_worker_delivery_keeps_order_and_reference_denominators(tmp_path):
    dm = schedule_dm(tmp_path)
    dm.training_schedule = "interleaved"
    dm.num_workers, dm.persistent_workers = 2, True
    loader = dm.train_dataloader()
    expected = [
        (
            w.loss_denominators,
            [(b.recording, b.row_start, len(b.ids)) for g in w.groups for b in g],
        )
        for w in loader.dataset
    ]
    for _ in range(2):
        actual = [
            (
                w.loss_denominators,
                [(b.recording, b.row_start, len(b.ids)) for g in w.groups for b in g],
            )
            for w in loader
        ]
        assert actual == expected


@pytest.mark.slurm
@pytest.mark.parametrize(
    "backend", ["reference", pytest.param("official", marks=pytest.mark.gpu)]
)
def test_objective_gradient_logging_preserves_updates_optimizer_and_rng(
    tmp_path, backend
):
    import lightning.pytorch as pl

    from graphids.callbacks import ObjectiveGradientLogger
    from graphids.models.event_graph_mamba import EventGraphMamba

    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")

    class VerifiedLogger(ObjectiveGradientLogger):
        def finish(self, net, window, batch_idx, cls, payload):
            actual = torch.cat(
                [
                    p.grad.detach().flatten()
                    if p.grad is not None
                    else torch.zeros_like(p).flatten()
                    for p in self._parameters
                ]
            )
            torch.testing.assert_close(
                self._classification + self._payload, actual, rtol=1e-4, atol=1e-6
            )
            super().finish(net, window, batch_idx, cls, payload)

    dm = schedule_dm(tmp_path)
    dm.training_schedule = "interleaved"

    def fit(name, observed):
        torch.manual_seed(42)
        net = EventGraphMamba(
            width=8,
            layers=1,
            d_state=3,
            d_conv=3,
            expand=1,
            dropout=0.2,
            backend=backend,
            schema_version=1,
            use_id_gap=False,
        )
        net.prepare_from_datamodule(dm)
        trainer = pl.Trainer(
            accelerator="cpu" if backend == "reference" else "gpu",
            devices=1,
            max_epochs=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            callbacks=[VerifiedLogger(every_n_steps=1)] if observed else [],
            default_root_dir=tmp_path / name,
        )
        trainer.fit(net, datamodule=dm)
        return (
            net,
            trainer,
            torch.get_rng_state(),
            torch.cuda.get_rng_state() if backend == "official" else None,
        )

    a, b = fit("plain", False), fit("observed", True)
    tolerance = (
        dict(rtol=0, atol=0) if backend == "reference" else dict(rtol=1e-4, atol=1e-6)
    )
    for name, value in a[0].state_dict().items():
        torch.testing.assert_close(value, b[0].state_dict()[name], **tolerance)
    for sa, sb in zip(
        a[1].optimizers[0].state.values(),
        b[1].optimizers[0].state.values(),
        strict=True,
    ):
        for key in sa:
            torch.testing.assert_close(sa[key], sb[key], **tolerance)
    torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)
    if backend == "official":
        torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)
    assert b[0]._gradient_observer is None
    rows = [
        json.loads(line)
        for line in (
            Path(b[1].default_root_dir) / ".graphids/objective-gradients.jsonl"
        )
        .read_text()
        .splitlines()
    ]
    assert len(rows) == b[1].global_step
    assert [row["optimizer_step"] for row in rows] == list(range(1, len(rows) + 1))
    assert all(
        row["task_gradients_measured"] and row["reference_denominators"] for row in rows
    )
