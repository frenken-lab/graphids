"""Small causal baseline; one shared network and independent recording states."""

import torch
from torch import nn


class CausalGRU(nn.Module):
    def __init__(self, *, width=128, layers=2, dropout=0.1):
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

    def forward(self, frames: torch.Tensor, state=None):
        """[B,T,51] -> [B,T] logits and [layers,B,width] carried history."""
        encoded = self.norm(self.projection(frames))
        output, following = self.gru(encoded, state)
        return self.classifier(output).squeeze(-1), following
