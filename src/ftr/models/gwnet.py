"""Graph WaveNet encoder (Wu et al., IJCAI 2019) with the shared day-ahead decoder.

Gated dilated causal temporal convolutions interleaved with diffusion graph convolutions
over (a) the geohash 8-neighbour adjacency as a random-walk matrix (it is symmetric, so
the forward and backward walks coincide) and (b) a learned adaptive adjacency
softmax(relu(E1 E2^T)). Skip connections are read at the last time step and form the
per-cell context for the decoder. ``use_graph=False`` (ablation) replaces the supports with
the identity, which leaves a purely temporal model.

Tensors are kept as [B, C, T, N] so that graph convolution is a plain matmul on the last
dimension (x @ A^T) and temporal convolutions use (k, 1) kernels.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ftr.models.common import DayAheadDecoder


def random_walk(adj: torch.Tensor) -> torch.Tensor:
    deg = adj.sum(1, keepdim=True).clamp(min=1e-6)
    return adj / deg


def dilations_for(input_len: int, n_layers: int, kernel: int = 2) -> list[int]:
    """Doubling dilations, cut so the receptive field 1 + sum(d * (k - 1)) fits the input."""
    out, total = [], 0
    for i in range(n_layers):
        d = 2 ** i
        room = (input_len - 1 - total) // (kernel - 1) - (n_layers - 1 - i)
        d = max(1, min(d, room))
        out.append(d)
        total += d * (kernel - 1)
    return out


class DiffusionConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, n_supports: int, order: int = 2, dropout: float = 0.3):
        super().__init__()
        self.order = order
        self.mlp = nn.Conv2d(c_in * (1 + n_supports * order), c_out, kernel_size=1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        """x [B, C, T, N]; supports [N, N] with A[i, j] = weight from j into i."""
        out = [x]
        for a in supports:
            at = a.t().to(x.dtype)
            x1 = x @ at
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = x1 @ at
                out.append(x1)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, n_cells: int, glob_dim: int, adj: torch.Tensor, input_len: int = 168,
                 channels: int = 32, skip_channels: int = 64, blocks: int = 4, layers_per_block: int = 2,
                 adaptive_adj: bool = True, use_graph: bool = True, emb_dim: int = 10, dropout: float = 0.3):
        super().__init__()
        self.use_graph = use_graph
        self.start = nn.Conv2d(3 + glob_dim, channels, kernel_size=1)
        self.symmetric = True
        if use_graph:
            a = adj.float()
            self.register_buffer("fwd", random_walk(a))
            self.symmetric = bool(torch.equal(a, a.T))
            if not self.symmetric:
                self.register_buffer("bwd", random_walk(a.T))
            n_sup = 1 + int(not self.symmetric) + int(adaptive_adj)
        else:
            self.register_buffer("eye", torch.eye(n_cells))
            n_sup = 1
            adaptive_adj = False
        self.adaptive = adaptive_adj
        if adaptive_adj:
            self.e1 = nn.Parameter(torch.randn(n_cells, emb_dim) * 0.1)
            self.e2 = nn.Parameter(torch.randn(emb_dim, n_cells) * 0.1)
        self.dilations = dilations_for(input_len, blocks * layers_per_block)
        self.filt = nn.ModuleList()
        self.gate = nn.ModuleList()
        self.skip = nn.ModuleList()
        self.gconv = nn.ModuleList()
        self.norm = nn.ModuleList()
        for d in self.dilations:
            self.filt.append(nn.Conv2d(channels, channels, (2, 1), dilation=(d, 1)))
            self.gate.append(nn.Conv2d(channels, channels, (2, 1), dilation=(d, 1)))
            self.skip.append(nn.Conv2d(channels, skip_channels, kernel_size=1))
            self.gconv.append(DiffusionConv(channels, channels, n_sup, order=2, dropout=dropout))
            self.norm.append(nn.BatchNorm2d(channels))
        self.end = nn.Sequential(nn.ReLU(), nn.Conv2d(skip_channels, skip_channels, kernel_size=1), nn.ReLU())
        self.decoder = DayAheadDecoder(n_cells, skip_channels, glob_dim, dropout=0.1)

    def supports(self) -> list[torch.Tensor]:
        if not self.use_graph:
            return [self.eye]
        s = [self.fwd] if self.symmetric else [self.fwd, self.bwd]
        if self.adaptive:
            s.append(F.softmax(F.relu(self.e1 @ self.e2), dim=1))
        return s

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x, m, p, g = b["x"], b["x_mask"], b["x_prior"], b["x_glob"]  # [B, L, N] x3, [B, L, F]
        B, L, N = x.shape
        glob = g.permute(0, 2, 1)[:, :, :, None].expand(B, g.shape[-1], L, N)
        h = self.start(torch.cat([torch.stack([x, m, p], dim=1), glob], dim=1))  # [B, C, L, N]
        sup = self.supports()
        skip = 0
        for i in range(len(self.dilations)):
            res = h
            z = torch.tanh(self.filt[i](h)) * torch.sigmoid(self.gate[i](h))
            skip = skip + self.skip[i](z[:, :, -1:])
            z = self.gconv[i](z, sup)
            h = self.norm[i](z + res[:, :, -z.shape[2]:])
        ctx = self.end(skip)[:, :, -1].permute(0, 2, 1)  # [B, N, skip]
        return self.decoder(ctx, b["y_glob"], b["y_prior"], b.get("cells"))
