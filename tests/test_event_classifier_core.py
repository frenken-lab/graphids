"""Classifier execution removes auxiliary work without changing classifier math."""

import json
from dataclasses import replace

import lightning.pytorch as pl
import numpy as np
import pytest
import torch

from graphids.callbacks import ObjectiveGradientLogger, RetainSelectedEventScores
from graphids.evaluation import EventScores, iter_score_chunks
from graphids.models.config import EventGraphMambaConfig
from scripts.event_repeat_report import grouped_report, read_predictions
from tests.event_fixtures import event_record, model, schedule_dm


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize(
    "backend",
    ["reference", pytest.param("official", marks=[pytest.mark.gpu, pytest.mark.slurm])],
)
def test_core_matches_full_classifier_outputs_states_gradients_and_update(
    tmp_path, graph, backend
):
    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    device = "cuda" if backend == "official" else "cpu"
    _, events = event_record(tmp_path, normal=True)
    full = model(backend, payload_weight=0, use_graph_context=graph).to(device)
    core = model(
        backend,
        payload_weight=0,
        execution_mode="classifier_only",
        use_graph_context=graph,
    ).to(device)
    assert not hasattr(core, "payload_head")
    assert all("payload" not in n for n, _ in core.named_parameters())
    for name, tensor in core.state_dict().items():
        torch.testing.assert_close(tensor, full.state_dict()[name], rtol=0, atol=0)
    # Identical explicit RNG isolates execution parity from construction RNG draws.
    full.dropout.p = core.dropout.p = 0.1
    states = [None, None]
    optimizers = [net.configure_optimizers() for net in (full, core)]
    for start, stop in ((0, 3), (3, events.count)):
        batch = events.batch(start, stop).to(device)
        batch = replace(batch, labels=batch.labels.clone())
        batch.labels[0] = -1
        outputs, following = [], []
        for i, net in enumerate((full, core)):
            torch.manual_seed(101 + start)
            net.zero_grad(set_to_none=True)
            out, state = net.scan([batch], states[i], detach=True)
            loss, _ = net.losses(out[0], batch)
            loss.backward()
            outputs.append(out[0])
            following.append(state)
        assert set(outputs[1]) == {"classification_logits"}
        torch.testing.assert_close(
            outputs[0]["classification_logits"],
            outputs[1]["classification_logits"],
            rtol=1e-5,
            atol=1e-6,
        )
        assert following[1][0].previous_bus is None
        for a, b in zip(following[0][0].caches, following[1][0].caches, strict=True):
            for x, y in zip(a, b, strict=True):
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            following[0][0].nodes, following[1][0].nodes, rtol=1e-5, atol=1e-6
        )
        original = dict(full.named_parameters())
        for name, p in core.named_parameters():
            if p.grad is None:
                assert original[name].grad is None
            else:
                torch.testing.assert_close(
                    p.grad, original[name].grad, rtol=1e-4, atol=1e-6
                )
        for net, optimizer in zip((full, core), optimizers, strict=True):
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
        for name, p in core.named_parameters():
            torch.testing.assert_close(p, original[name], rtol=1e-5, atol=1e-6)
        states = following


def test_core_validation_and_cross_mode_resume():
    for weights in (
        {},
        {"payload_weight": 0.1},
        {"payload_weight": 0, "classification_weight": 2},
    ):
        with pytest.raises(ValueError, match="weights 1/0"):
            EventGraphMambaConfig(execution_mode="classifier_only", **weights)
    full = model(payload_weight=0)
    core = model(payload_weight=0, execution_mode="classifier_only")
    for source, target in ((full, core), (core, full)):
        with pytest.raises(ValueError, match="cross-mode resume"):
            target.on_load_checkpoint(
                dict(
                    event_input_contract=dict(
                        schema_version=1,
                        source_manifest_digest="source",
                        epoch_boundary=True,
                        model_config=dict(source.hparams),
                    )
                )
            )


def test_core_classifier_uses_raw_payload_and_preserves_causality(tmp_path):
    _, events = event_record(tmp_path)
    net = model(payload_weight=0, execution_mode="classifier_only").eval()
    batch = events.batch(0, events.count)
    original, state = net.stream(batch)
    payload = batch.payload.clone()
    payload[-1] = 255 - payload[-1]
    changed, _ = net.stream(replace(batch, payload=payload))
    torch.testing.assert_close(
        original["classification_logits"][:-1],
        changed["classification_logits"][:-1],
        rtol=0,
        atol=0,
    )
    assert not torch.equal(
        original["classification_logits"][-1], changed["classification_logits"][-1]
    )
    assert state.next_row == events.count and state.previous_bus is None


def test_classifier_only_artifact_and_repeat_report(tmp_path):
    from types import SimpleNamespace

    values = np.array(
        [
            [0, 1, 0, 0.1, np.nan, 0],
            [1, 1, 1, 0.9, np.nan, 0],
            [2, 1, -1, 0.8, np.nan, 0],
        ]
    )
    writer = EventScores(tmp_path, heads=("classification",))
    writer.write(values, recording="a", source_digest="a", row_start=0)
    metrics = writer.finish({"a": 3})
    assert metrics["classification_frame_ap"] == 1
    assert not any(k.startswith("payload") for k in metrics)
    np.testing.assert_equal(next(iter_score_chunks(tmp_path))[1], values)
    records = dict(
        a=dict(
            recording=SimpleNamespace(role="val_query", payload_length_verified=True),
            digest="a",
            arrays=dict(
                times=values[:, 0],
                ids=values[:, 1],
                labels=values[:, 2],
                lengths=np.ones(3),
            ),
        )
    )
    scores = read_predictions(tmp_path, records)
    detail = grouped_report(scores, {"a": "normal"}, ["a"], heads=("classification",))
    assert detail["aggregate"]["classification"]["frame_ap"] == 1
    assert "payload" not in detail["aggregate"]
    assert set(detail["normal_budget_points"]) == {"classification"}
    assert detail["by_recording"]["a"]["head_disagreement"] == []
    assert json.loads((tmp_path / "index.json").read_text())["heads"] == [
        "classification"
    ]


@pytest.mark.slurm
@pytest.mark.parametrize(
    "backend", ["reference", pytest.param("official", marks=pytest.mark.gpu)]
)
def test_core_complete_epochs_scores_normalizers_and_resume(tmp_path, backend):
    from graphids.data.events import EventRecording

    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    dm = schedule_dm(tmp_path)
    # Exercise fitted-buffer ownership with representation-v2 fixtures.
    from graphids.data.representation import CANEventRepresentationConfig

    dm.representation_cfg = CANEventRepresentationConfig(schema_version=2)
    dm.event_recordings = {
        k: EventRecording(r.path, local_context=True)
        for k, r in dm.event_recordings.items()
    }

    def fit(name, epochs, checkpoint=None):
        net = model(
            backend,
            schema_version=2,
            use_id_gap=True,
            payload_weight=0,
            execution_mode="classifier_only",
        )
        trainer = pl.Trainer(
            accelerator="gpu" if backend == "official" else "cpu",
            devices=1,
            max_epochs=epochs,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            callbacks=[
                ObjectiveGradientLogger(every_n_steps=1),
                RetainSelectedEventScores(),
            ],
            default_root_dir=tmp_path / name,
        )
        net.prepare_from_datamodule(dm, fit_normalizers=checkpoint is None)
        trainer.fit(net, datamodule=dm, ckpt_path=checkpoint)
        assert net._epoch_complete and not net._training_states
        assert not any("payload" in k for k in trainer.callback_metrics)
        rows = [
            json.loads(line)
            for line in (tmp_path / name / ".graphids/objective-gradients.jsonl")
            .read_text()
            .splitlines()
        ]
        assert rows and not any(r["task_gradients_measured"] for r in rows)
        assert all("shared_cosine" not in r for r in rows)
        return net, trainer

    continuous, full = fit("full", 2)
    _, first = fit("first", 1)
    checkpoint = tmp_path / "core.ckpt"
    first.save_checkpoint(checkpoint)
    resumed, final = fit("resumed", 2, checkpoint)
    assert full.global_step == final.global_step
    for name, tensor in continuous.state_dict().items():
        torch.testing.assert_close(
            tensor,
            resumed.state_dict()[name],
            rtol=1e-4 if backend == "official" else 0,
            atol=1e-6 if backend == "official" else 0,
        )
