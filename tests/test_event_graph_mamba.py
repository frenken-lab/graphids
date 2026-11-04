"""Message preservation, causal graph/Mamba state, and runnable training contracts."""

import json
from dataclasses import replace

import lightning.pytorch as pl
import pytest
import torch

from graphids.data.events import (
    EventChunks,
    EventRecording,
    materialize_events,
)
from graphids.data.recordings import (
    iter_rows,
    read_rows,
)
from tests.event_fixtures import event_record, model, source_dm


def test_all_frames_payload_lengths_tied_timestamps_and_order_survive(tmp_path):
    rec, events = event_record(tmp_path)
    original = read_rows(rec)
    assert list(iter_rows(rec)) == original
    batch = events.batch(0, events.count)
    assert len(batch.ids) == len(original) == 6
    for i, row in enumerate(original):
        length = int(batch.lengths[i])
        assert bytes(batch.payload[i, :length].tolist()) == row["data"]
        assert int(batch.ids[i]) == int(row["id"], 16)
        assert float(batch.timestamps[i]) == row["time"]
        assert int(batch.labels[i]) == row["label"]
    assert batch.labels.tolist() == [0, 1, 0, 0, 0, 0]
    assert batch.timestamps[1] == batch.timestamps[2]
    assert batch.payload[1, 0] == 255  # would be overwritten in a snapshot
    assert batch.payload[2, 0] == 0
    assert batch.lengths.tolist() == [7, 7, 7, 1, 7, 0]


def test_chunks_have_exact_scored_coverage_and_real_preceding_time(tmp_path):
    _, events = event_record(tmp_path)
    data = EventChunks([events], chunk_events=2)
    rows = []
    for i in range(len(data)):
        batch = data[i]
        indices = torch.arange(batch.row_start, batch.row_start + len(batch.ids))
        rows.extend(indices[batch.scored].tolist())
        full = events.batch(0, events.count)
        torch.testing.assert_close(
            batch.times, full.times[batch.row_start : batch.row_start + len(batch.ids)]
        )
    assert rows == list(range(events.count))


def test_unknown_labels_and_unverified_payload_provenance_not_fabricated(tmp_path):
    rec, _ = event_record(tmp_path)
    rec = replace(rec, labels_verified=False, payload_length_verified=False)
    events = EventRecording(materialize_events(rec, tmp_path / "cache"))
    batch = events.batch(0, events.count)
    assert batch.labels.tolist() == [-1] * 6
    net = model()
    output = net(batch)
    loss, parts = net.losses(output, batch)
    assert float(loss) == 0
    assert float(parts["payload"]) == 0
    assert batch.payload[1, 0] == 255  # raw observed bytes still available


def test_fields_are_reversible_and_contain_no_label_or_recording_features(tmp_path):
    _, events = event_record(tmp_path)
    batch = events.batch(0, events.count)
    net = model()
    fields, _ = net.fields(batch)
    assert fields.shape == (6, 48)
    assert torch.equal((fields[:, :8] * 255).round().byte(), batch.payload)
    bits = fields[:, 16:45].long()
    assert torch.equal((bits * (1 << torch.arange(29))).sum(-1), batch.ids)
    changed = replace(
        batch,
        labels=1 - batch.labels,
        recording="different",
        verified_normal=True,
        source_digest="other",
    )
    torch.testing.assert_close(net.fields(changed)[0], fields)


def test_heads_obey_current_and_future_frame_causality(tmp_path):
    """Classification sees the current frame; payload forecasting sees only the past."""
    _, events = event_record(tmp_path)
    batch = events.batch(0, events.count)
    altered = replace(
        batch,
        payload=batch.payload.clone(),
        ids=batch.ids.clone(),
        times=batch.times.clone(),
        labels=1 - batch.labels,
    )
    altered.payload[3:] = 255
    altered.ids[3:] = 2**29 - 1
    altered.times[3:] += 10
    altered.routing_ids = tuple(int(x) for x in altered.ids)
    altered.routing = None
    net = model().eval()
    a, b = net.scan([batch])[0][0], net.scan([altered])[0][0]
    for name in a:
        torch.testing.assert_close(a[name][:3], b[name][:3])
    # The injected frame actually reaches the model: changing it changes its score.
    changed = replace(batch, payload=batch.payload.clone())
    changed.payload[1] = 0
    changed_output = net(changed)
    assert not torch.allclose(
        changed_output["classification_logits"][1], a["classification_logits"][1]
    )
    torch.testing.assert_close(
        a["payload_logits"][:2], changed_output["payload_logits"][:2]
    )
    assert not torch.allclose(
        a["payload_logits"][2], changed_output["payload_logits"][2]
    )


def test_capacity_limits_fail_instead_of_dropping_messages(tmp_path):
    _, events = event_record(tmp_path)
    batch = events.batch(0, events.count)
    with pytest.raises(ValueError, match="node capacity"):
        model(node_capacity=1)(batch)
    with pytest.raises(ValueError, match="graph capacity"):
        model(max_graph_tokens=1)(batch)


def test_checkpoint_restore_cannot_replace_prepared_source_identity():
    net = model()
    net._source_manifest_digest = "current"
    with pytest.raises(ValueError, match="manifest differs"):
        net.on_load_checkpoint(
            {
                "event_input_contract": {
                    "schema_version": 1,
                    "source_manifest_digest": "different",
                }
            }
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires official CUDA backend"
)
@pytest.mark.slurm
@pytest.mark.gpu
def test_official_lightning_gpu_fit_and_complete_validation(tmp_path):
    dm = source_dm(tmp_path)
    net = model("official")
    net.prepare_from_datamodule(dm)

    class DeviceCheck(pl.Callback):
        seen = 0

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            assert next(pl_module.parameters()).is_cuda
            assert all(
                b.payload.is_cuda and b.ids.is_cuda for g in batch.groups for b in g
            )
            self.seen += 1

    device_check = DeviceCheck()
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=1,
        callbacks=[device_check],
        default_root_dir=tmp_path / "cuda-run",
    )
    trainer.fit(net, datamodule=dm)
    assert device_check.seen == 1
    index = json.loads(
        (tmp_path / "cuda-run/artifacts/val-events-epoch0000/index.json").read_text()
    )
    assert index["coverage"] == {"validation": 6}
