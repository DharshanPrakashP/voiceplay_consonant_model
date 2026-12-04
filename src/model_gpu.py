"""Multi-scale Dilated 1D-CNN + BiGRU Consonant/Vowel/Noise-Cough detector."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ConsonantBiGRU(nn.Module):
    """
    4-class frame-level & sequence-level speech/consonant detector:
      logits[..., 0] -> consonant
      logits[..., 1] -> vowel
      logits[..., 2] -> noise / clap / cough
      logits[..., 3] -> human voice
    Input:  (B, T, 26)
    Output: (B, T, 4)
    """

    def __init__(self, in_features: int = 26, channels: int = 96, gru_hidden: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.res1 = ResBlock1D(channels, dilation=1)
        self.res2 = ResBlock1D(channels, dilation=2)
        self.gru = nn.GRU(
            channels,
            gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(gru_hidden * 2),
            nn.Linear(gru_hidden * 2, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.res1(h)
        h = self.res2(h)
        h, _ = self.gru(h.transpose(1, 2))
        return self.head(h)
