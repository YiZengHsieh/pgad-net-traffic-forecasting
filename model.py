"""PGAD-Net: Periodic-Gated Adaptive Diffusion Network for traffic forecasting.

Recent-window encoder: dilated gated causal convolutions interleaved with
two-hop graph diffusion over (i) a training-correlation graph and (ii) a
learned adaptive graph.  A periodic-memory branch encodes the daily and
weekly lag sequences aligned to the forecast horizon; a time-of-day gate
controls how much periodic memory enters the horizon head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Diffusion(nn.Module):
    """One-hop diffusion W0 x + W1 (A x) over the top-8 sparsified mixed
    adjacency A (stored dense; N is small)."""

    def __init__(self, hidden):
        super().__init__()
        self.w0 = nn.Linear(hidden, hidden)
        self.w1 = nn.Linear(hidden, hidden)

    def forward(self, x, adj):
        b, t, n, c = x.shape
        ax = adj @ x.permute(2, 0, 1, 3).reshape(n, b * t * c)
        ax = ax.view(n, b, t, c).permute(1, 2, 0, 3)
        return self.w0(x) + self.w1(ax)


class ResidualBlock(nn.Module):
    """Gated dilated causal convolution (kernel 2, implemented as two
    channel-mixing linear maps on h_t and h_{t-d}) + graph diffusion."""

    def __init__(self, hidden, dilation, dropout=0.0):
        super().__init__()
        self.dilation = dilation
        self.f0 = nn.Linear(hidden, hidden)
        self.f1 = nn.Linear(hidden, hidden)
        self.g0 = nn.Linear(hidden, hidden)
        self.g1 = nn.Linear(hidden, hidden)
        self.diffusion = Diffusion(hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, adj):
        d = self.dilation
        x_pad = F.pad(x, (0, 0, 0, 0, d, 0))           # causal left pad
        cur, prev = x_pad[:, d:], x_pad[:, :-d]
        z = torch.tanh(self.f0(cur) + self.f1(prev)) * \
            torch.sigmoid(self.g0(cur) + self.g1(prev))
        z = self.diffusion(z, adj)
        return self.norm(x + F.relu(z))


class PGADNet(nn.Module):
    def __init__(self, n_nodes, corr_adj, hidden=20, horizon=12, in_steps=12,
                 use_adaptive=True, use_periodic=True, use_gate=True,
                 use_corr=True, use_dilated=True, dropout=0.1):
        super().__init__()
        self.hidden, self.horizon = hidden, horizon
        self.use_adaptive, self.use_periodic = use_adaptive, use_periodic
        self.use_corr = use_corr
        self.use_gate = use_gate
        self.register_buffer("corr_adj", corr_adj)
        # adaptive graph embeddings (Graph WaveNet style)
        self.emb1 = nn.Parameter(torch.randn(n_nodes, 10) * 0.1)
        self.emb2 = nn.Parameter(torch.randn(n_nodes, 10) * 0.1)
        # learnable mixture weight between correlation and adaptive graphs
        self.graph_mix = nn.Parameter(torch.zeros(1))
        self.input_proj = nn.Linear(3, hidden)         # value, sin(tod), cos(tod)
        dilations = [1, 2, 4] if use_dilated else [1, 1, 1]
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden, d, dropout) for d in dilations])
        # periodic-memory branch: daily + weekly lag per horizon step
        self.periodic_proj = nn.Linear(2, hidden)
        self.periodic_attn = nn.Parameter(torch.zeros(horizon))
        self.periodic_lin = nn.Linear(hidden, hidden)
        self.tod_emb = nn.Embedding(288, 16)
        self.gate = nn.Sequential(nn.Linear(16 + hidden, hidden), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, horizon))

    def adaptive_adj(self):
        a = F.relu(self.emb1 @ self.emb2.T)
        return F.softmax(a, dim=1)

    def forward(self, x, tod, periodic, return_gate=False):
        """x [B,T,N] normalised values; tod [B] start index mod 288;
        periodic [B,H,N,2] normalised daily/weekly lags aligned to horizon."""
        b, t, n = x.shape
        steps = (tod[:, None] + torch.arange(t, device=x.device)[None, :]) % 288
        ang = 2 * torch.pi * steps.float() / 288.0
        feats = torch.stack([x, torch.sin(ang)[:, :, None].expand(b, t, n),
                             torch.cos(ang)[:, :, None].expand(b, t, n)], dim=-1)
        h = self.input_proj(feats)
        if self.use_corr and self.use_adaptive:
            alpha = torch.sigmoid(self.graph_mix)
            adj = alpha * self.corr_adj + (1 - alpha) * self.adaptive_adj()
        elif self.use_corr:
            adj = self.corr_adj
        elif self.use_adaptive:
            adj = self.adaptive_adj()
        else:
            adj = torch.eye(n, device=x.device)
        top_w, top_idx = torch.topk(adj, k=min(8, n), dim=1)
        top_w = top_w / top_w.sum(dim=1, keepdim=True).clamp(min=1e-9)
        adj_sparse = torch.zeros_like(adj).scatter(1, top_idx, top_w)
        for block in self.blocks:
            h = block(h, adj_sparse)
        recent = h[:, -1]                              # [B, N, C]
        gate_val = None
        if self.use_periodic:
            p = self.periodic_proj(periodic)           # [B,H,N,C]
            alpha = torch.softmax(self.periodic_attn, dim=0)
            p = self.periodic_lin(F.relu(
                torch.einsum("h,bhnc->bnc", alpha, p)))
            if self.use_gate:
                tod_future = (tod + t) % 288
                g_in = torch.cat([self.tod_emb(tod_future)[:, None, :].expand(b, n, 16),
                                  recent], dim=-1)
                gate_val = self.gate(g_in)             # [B,N,C]
            else:
                gate_val = torch.full_like(recent, 0.5)
            fused = recent + gate_val * p
        else:
            fused = recent
        out = self.head(fused)                         # [B,N,H]
        out = out.permute(0, 2, 1)                     # [B,H,N]
        if return_gate:
            return out, gate_val
        return out


class GRUBaseline(nn.Module):
    """Node-shared GRU over the recent window (no graph, no periodic memory)."""

    def __init__(self, hidden=32, horizon=12):
        super().__init__()
        self.hidden, self.horizon = hidden, horizon
        self.gru = nn.GRU(3, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x, tod, periodic):
        b, t, n = x.shape
        steps = (tod[:, None] + torch.arange(t, device=x.device)[None, :]) % 288
        ang = 2 * torch.pi * steps.float() / 288.0
        feats = torch.stack([x, torch.sin(ang)[:, :, None].expand(b, t, n),
                             torch.cos(ang)[:, :, None].expand(b, t, n)], dim=-1)
        feats = feats.permute(0, 2, 1, 3).reshape(b * n, t, 3)
        _, h = self.gru(feats)
        return self.head(h[-1]).view(b, n, self.horizon).permute(0, 2, 1)
