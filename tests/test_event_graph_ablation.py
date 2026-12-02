"""A component ablation removes graph context without changing causal state."""

from functools import partial

import pytest
import torch

from tests.event_fixtures import event_record, model
from tests.event_reference import serial_loss, serial_scan


@pytest.mark.parametrize(
    "backend",
    ["reference", pytest.param("official", marks=[pytest.mark.gpu, pytest.mark.slurm])],
)
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("execution_mode", ["full", "classifier_only"])
def test_graph_readout_matches_serial_outputs_state_and_gradients(
    tmp_path, backend, graph, execution_mode
):
    if backend == "official" and not torch.cuda.is_available():
        pytest.skip("official CUDA required")
    device = "cuda" if backend == "official" else "cpu"
    batches = [
        event_record(tmp_path, key=key, normal=normal)[1].batch(0, 6).to(device)
        for key, normal in (("normal", True), ("attack", False))
    ]
    options = dict(
        use_graph_context=graph,
        execution_mode=execution_mode,
        payload_weight=1 if execution_mode == "full" else 0,
    )
    serial = model(backend, **options).to(device)
    optimized = model(backend, **options).to(device)
    results = []
    for net in (serial, optimized):
        scan = partial(serial_scan, net) if net is serial else net.scan
        _, incoming = scan([b.slice(0, 2) for b in batches], detach=True)
        current = [b.slice(2, 6) for b in batches]
        output, following = scan(current, incoming, detach=True)
        loss = sum(
            serial_loss(net, out, batch) if net is serial else net.losses(out, batch)[0]
            for out, batch in zip(output, current, strict=True)
        )
        loss.backward()
        results.append((output, following, loss.detach()))
    torch.testing.assert_close(results[0][2], results[1][2], rtol=4e-4, atol=4e-5)
    for left, right in zip(results[0][0], results[1][0], strict=True):
        for name in left:
            torch.testing.assert_close(left[name], right[name], rtol=4e-4, atol=4e-5)
    for a, b in zip(results[0][1], results[1][1], strict=True):
        assert (a.recording, a.source_digest, a.next_row, a.ids) == (
            b.recording,
            b.source_digest,
            b.next_row,
            b.ids,
        )
        torch.testing.assert_close(a.nodes, b.nodes, rtol=4e-4, atol=4e-5)
        if execution_mode == "full":
            torch.testing.assert_close(
                a.previous_bus, b.previous_bus, rtol=4e-4, atol=4e-5
            )
        else:
            assert a.previous_bus is b.previous_bus is None
        for left, right in zip(a.caches, b.caches, strict=True):
            for actual, expected in zip(left, right, strict=True):
                torch.testing.assert_close(actual, expected, rtol=4e-4, atol=4e-5)
    for (name, a), (_, b) in zip(
        serial.named_parameters(), optimized.named_parameters(), strict=True
    ):
        if not graph and name.startswith(("query.", "key.", "value.", "graph_gate.")):
            assert a.grad is None and b.grad is None
        else:
            assert a.grad is not None and b.grad is not None
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-2, atol=1e-4, msg=name)


@pytest.mark.parametrize("enabled", [False, True])
def test_graph_parameter_perturbation_affects_only_enabled_context(tmp_path, enabled):
    _, events = event_record(tmp_path, normal=True)
    batch = events.batch(0, 6)
    net = model(use_graph_context=enabled).eval()
    before = net(batch)
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if name.startswith(("query.", "key.", "value.", "graph_gate.")):
                parameter.add_(torch.randn_like(parameter) * 100)
    after = net(batch)
    torch.testing.assert_close(
        before["payload_logits"], after["payload_logits"], rtol=0, atol=0
    )
    if enabled:
        assert not torch.allclose(
            before["classification_logits"], after["classification_logits"]
        )
    else:
        torch.testing.assert_close(
            before["classification_logits"],
            after["classification_logits"],
            rtol=0,
            atol=0,
        )


def test_removed_graph_parameters_receive_no_adamw_updates(tmp_path):
    _, events = event_record(tmp_path, normal=True)
    batch = events.batch(0, 6)
    net = model(use_graph_context=False)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    optimizer = net.configure_optimizers()
    net.losses(net(batch), batch)[0].backward()
    optimizer.step()
    for name, parameter in net.named_parameters():
        if name.startswith(("query.", "key.", "value.", "graph_gate.")):
            assert parameter.grad is None and parameter not in optimizer.state
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert any(
        not torch.equal(p, before[n])
        for n, p in net.named_parameters()
        if n.startswith("temporal.")
    )


def test_legacy_checkpoint_defaults_to_graph_and_cannot_silently_disable_it():
    net = model()
    legacy = dict(net.hparams)
    legacy.pop("use_graph_context")
    checkpoint = {
        "event_input_contract": {
            "schema_version": 1,
            "source_manifest_digest": "source",
            "epoch_boundary": True,
            "model_config": legacy,
        }
    }
    net.on_load_checkpoint(checkpoint)
    assert net.hparams.use_graph_context is True
    with pytest.raises(ValueError, match="model configuration differs"):
        model(use_graph_context=False).on_load_checkpoint(checkpoint)
