"""Pieces shared by the deep models: feature selection and the day-ahead decoder.

Both deep models encode the 168-hour input into one context vector per cell. The same
decoder then predicts, for every target hour and cell, a correction to the historical-
average prior from [context, target-hour global features, prior, cell embedding]. The
two models therefore differ only in the encoder (graph-free LSTM vs Graph WaveNet).
"""
from __future__ import annotations

import torch
from torch import nn

HOLIDAY_COLS = ("is_holiday", "is_bayram", "is_arife")
WEATHER_PREFIXES = ("europe_", "asia_")


def select_features(names: list[str], holiday: bool = True, weather: bool = True) -> list[int]:
    """Column indices of the global features kept for an ablation setting."""
    keep = []
    for i, n in enumerate(names):
        if not holiday and n in HOLIDAY_COLS:
            continue
        if not weather and n.startswith(WEATHER_PREFIXES):
            continue
        keep.append(i)
    return keep


class DayAheadDecoder(nn.Module):
    def __init__(self, n_cells: int, ctx_dim: int, glob_dim: int, emb_dim: int = 16,
                 hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_cells, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim + glob_dim + 1 + emb_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)  # start exactly at the prior

    def forward(self, ctx: torch.Tensor, y_glob: torch.Tensor, y_prior: torch.Tensor,
                cells: torch.Tensor | None = None) -> torch.Tensor:
        """ctx [B, N, C], y_glob [B, H, F], y_prior [B, H, N] -> prediction [B, H, N] (normalised).

        ``cells`` holds the cell ids when the batch uses a subset of the cells.
        """
        B, N, C = ctx.shape
        H = y_glob.shape[1]
        emb = self.emb.weight if cells is None else self.emb(cells)
        parts = [
            ctx[:, None].expand(B, H, N, C),
            y_glob[:, :, None].expand(B, H, N, y_glob.shape[-1]),
            y_prior[..., None],
            emb[None, None].expand(B, H, N, -1),
        ]
        delta = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
        return y_prior + delta
