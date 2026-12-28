"""Small causal baseline; one shared network and independent recording states."""

from __future__ import annotations

import torch
from torch import nn


class CausalGRU(nn.Module):
    """Project the same 51 frame features used by GraphIDS, then classify causally."""

    def __init__(
        self, *, width: int = 128, layers: int = 2, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(51, width)
        self.norm = nn.LayerNorm(width)
        self.gru = nn.GRU(
            width,
            width,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.classifier = nn.Linear(width, 1)

    def forward(
        self, frames: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logits [B, T] and following GRU history [layers, B, width].

        Frames have shape [B, T, 51]. Each batch entry is an independent stream;
        the caller carries its state between chunks and resets it per recording.
        Passing no state starts every stream with zero history.
        """
        encoded = self.norm(self.projection(frames))
        output, following = self.gru(encoded, state)
        return self.classifier(output).squeeze(-1), following
