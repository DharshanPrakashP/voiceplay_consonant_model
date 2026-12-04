"""Lightweight 1D-CNN + GRU streaming consonant detector."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConsonantNet(nn.Module):
    """
    Frame-level consonant vs. non-consonant (vowel/silence/noise) classifier.
    Input shape:  (B, T, 24)
    Output shape: (B, T, 2) -> [consonant_logit, voice_logit]
    """

    def __init__(self, in_features: int = 24, hidden_dim: int = 48) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 24)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h, _ = self.gru(h)
        return self.head(h)
