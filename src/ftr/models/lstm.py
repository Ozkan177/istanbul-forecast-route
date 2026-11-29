"""Graph-free LSTM: one LSTM shared by all cells encodes each cell's own input week."""
from __future__ import annotations

import torch
from torch import nn

from ftr.models.common import DayAheadDecoder


class LSTMForecaster(nn.Module):
    def __init__(self, n_cells: int, glob_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        in_dim = 3 + glob_dim  # speed, observed flag, prior, global features
        self.inp = nn.Linear(in_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.decoder = DayAheadDecoder(n_cells, hidden, glob_dim, dropout=dropout)

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x, m, p, g = b["x"], b["x_mask"], b["x_prior"], b["x_glob"]  # [B, L, N] x3, [B, L, F]
        B, L, N = x.shape
        per_cell = torch.stack([x, m, p], dim=-1)  # [B, L, N, 3]
        glob = g[:, :, None].expand(B, L, N, g.shape[-1])
        seq = torch.cat([per_cell, glob], dim=-1).permute(0, 2, 1, 3).reshape(B * N, L, -1)
        out, _ = self.lstm(torch.relu(self.inp(seq)))
        ctx = out[:, -1].reshape(B, N, -1)
        return self.decoder(ctx, b["y_glob"], b["y_prior"], b.get("cells"))
