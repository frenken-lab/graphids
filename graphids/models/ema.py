"""Parameter-only EMA; fitted buffers and chronological state stay model-owned."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


class ParameterEMA:
    """A non-module shadow: never registered with the model or its optimizer."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.parameters = {
            name: p.detach().clone() for name, p in model.named_parameters()
        }

    def to_model(self, model: nn.Module) -> None:
        """Match each shadow tensor to its live parameter's device and dtype."""
        # Test-time device moves can run inside inference_mode. Keep the shadow
        # writable by a later fit on the same model instance.
        with torch.inference_mode(False):
            for name, p in model.named_parameters():
                value = self.parameters[name].to(p)
                self.parameters[name] = value.clone() if value.is_inference() else value

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Apply shadow = decay * shadow + (1 - decay) * live after an update."""
        for name, p in model.named_parameters():
            self.parameters[name].mul_(self.decay).add_(p, alpha=1 - self.decay)
        self.updates += 1

    @contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        """Restore live parameters even if scoring fails; no buffers are swapped."""
        if model.training:
            raise ValueError("EMA parameter application requires eval mode")
        with torch.no_grad():
            self.to_model(model)
            live = {name: p.detach().clone() for name, p in model.named_parameters()}
            try:
                for name, p in model.named_parameters():
                    p.copy_(self.parameters[name])
                yield
            finally:
                for name, p in model.named_parameters():
                    p.copy_(live[name])

    def state_dict(self) -> dict[str, object]:
        """Copy named shadows and update metadata without exposing writable aliases."""
        return dict(
            version=1,
            decay=self.decay,
            updates=self.updates,
            parameters={name: p.clone() for name, p in self.parameters.items()},
        )

    def load_state_dict(self, state: object) -> None:
        """Validate checkpoint identity, tensor shapes and finite values before loading."""
        if (
            not isinstance(state, dict)
            or state.get("version") != 1
            or state.get("decay") != self.decay
            or type(state.get("updates")) is not int
            or state["updates"] < 0
            or not isinstance(state.get("parameters"), dict)
            or state["parameters"].keys() != self.parameters.keys()
        ):
            raise ValueError("invalid or incompatible EMA checkpoint state")
        for name, expected in self.parameters.items():
            value = state["parameters"][name]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != expected.shape
                or value.dtype != expected.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid EMA parameter: {name}")
        self.parameters = {
            name: p.detach().clone() for name, p in state["parameters"].items()
        }
        self.updates = state["updates"]
