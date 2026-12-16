"""Resource guards preserve supported predictions and never evict excess IDs."""

import copy

import pytest
import torch
from pydantic import ValidationError

from graphids.comparison_assessment import GraphExecutionLimits
from graphids.data.events import EventRecording, materialize_events
from tests.event_fixtures import event_record, model, write_record


def test_larger_guards_preserve_every_weight_and_supported_prediction(tmp_path):
    _, events = event_record(tmp_path)
    original = model().eval()
    enlarged = copy.deepcopy(original)
    GraphExecutionLimits(node_capacity=1024, max_graph_tokens=16777216).apply(enlarged)
    for key, value in original.state_dict().items():
        assert torch.equal(value, enlarged.state_dict()[key])
    with torch.no_grad():
        expected = original(events.batch(0, events.count))
        actual = enlarged(events.batch(0, events.count))
    for key in expected:
        assert torch.equal(expected[key], actual[key])


def test_expanded_guard_scores_all_frames_beyond_original_capacity(tmp_path):
    rec = write_record(
        tmp_path,
        rows=[(i / 1000, f"{i % 646:03X}", "01", 0) for i in range(1292)],
    )
    events = EventRecording(materialize_events(rec, tmp_path / "cache"))
    net = model().eval()
    batch = events.batch(0, events.count)
    with pytest.raises(ValueError, match="node capacity"):
        net(batch)
    GraphExecutionLimits(node_capacity=1024, max_graph_tokens=16777216).apply(net)
    with torch.no_grad():
        outputs, states = net.scan([batch])
    assert len(states[0].ids) == 646
    assert outputs[0]["classification_logits"].shape == (1292,)
    assert torch.isfinite(outputs[0]["classification_logits"]).all()


@pytest.mark.parametrize(
    "values",
    [
        {"node_capacity": 511},
        {"max_graph_tokens": 8388607},
        {"node_capacity": "1024"},
        {"width": 64},
    ],
)
def test_execution_declaration_cannot_lower_guards_or_change_model(values):
    with pytest.raises(ValidationError):
        GraphExecutionLimits(**values)
