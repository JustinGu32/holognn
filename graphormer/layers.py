"""Graphormer-style transformer layers for HoloGNN.

All tensors carry an explicit M axis (PEARL sample count) as the batch dimension
of multi-head self-attention. M is preserved end-to-end through this stack — it
is collapsed only later by the reduction map in GraphormerHolo.

Attention uses `torch.nn.attention.flex_attention.flex_attention`, PyTorch's
memory-efficient kernel that supports arbitrary additive score modifications
(our PEARL edge-PE bias) through a `score_mod` callback. Vs naive softmax-based
attention, memory for the attention matrix drops from O(M·H·N²) to O(M·H·N) by
tiling. This is forward-compatible with sparse k-hop attention via `block_mask`
if we later need to scale past ~100k nodes where O(N²) compute becomes the
bottleneck.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention as _flex_attention

# torch.compile the kernel once per process. FlexAttention's kernel is a hot
# path; compiling removes Python overhead and lets it fuse with score_mod.
flex_attention = torch.compile(_flex_attention, dynamic=False)


class EdgePEEncoder(nn.Module):
    """PEARL PE -> attention bias. No averaging over M (kept per-sample)."""

    def __init__(self, pe_dims, num_heads, mode='scalar', mlp_hidden=64):
        super().__init__()
        if mode not in ('scalar', 'mlp'):
            raise ValueError(f"edge_pe_mode must be 'scalar' or 'mlp', got {mode!r}")
        self.mode = mode
        self.num_heads = num_heads
        if mode == 'mlp':
            self.mlp = nn.Sequential(
                nn.Linear(2 * pe_dims, mlp_hidden),
                nn.ReLU(),
                nn.Linear(mlp_hidden, num_heads),
            )

    def forward(self, pe):
        """
        pe: (M, N, pe_dims)
        Returns:
            scalar: (M, N, N)
            mlp:    (M, N, N, num_heads)
        """
        if self.mode == 'scalar':
            return torch.bmm(pe, pe.transpose(-1, -2))  # (M, N, N)

        M, N, d = pe.shape
        pe_i = pe.unsqueeze(2).expand(-1, -1, N, -1)
        pe_j = pe.unsqueeze(1).expand(-1, N, -1, -1)
        pe_ij = torch.cat([pe_i, pe_j], dim=-1)  # (M, N, N, 2d)
        return self.mlp(pe_ij)  # (M, N, N, num_heads)


class GraphormerLayer(nn.Module):
    """Multi-head self-attention + FFN, with per-sample edge-PE attention bias.

    Input x:       (M, N, d_model)
    Input edge_pe: (M, N, N) scalar bias, (M, N, N, H) per-head bias, or None
    Output:        (M, N, d_model)
    """

    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.0,
                 edge_pe_mode='scalar', use_ffn=True):
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model={d_model} must be divisible by num_heads={num_heads}"
        )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = self.d_head ** -0.5
        self.edge_pe_mode = edge_pe_mode
        self.use_ffn = use_ffn

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(d_model)

        if use_ffn:
            d_ff = d_ff or 4 * d_model
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )
            self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, edge_pe):
        M, N, _ = x.shape

        q = self.W_q(x).view(M, N, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(M, N, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(M, N, self.num_heads, self.d_head).transpose(1, 2)

        if edge_pe is None:
            score_mod = None
        elif self.edge_pe_mode == 'scalar':
            # edge_pe: (M, N, N). Broadcast across heads in score_mod.
            def score_mod(score, b, h, q_idx, k_idx):
                return score + edge_pe[b, q_idx, k_idx]
        else:
            # edge_pe: (M, N, N, H). Per-head bias.
            def score_mod(score, b, h, q_idx, k_idx):
                return score + edge_pe[b, q_idx, k_idx, h]

        ctx = flex_attention(q, k, v, score_mod=score_mod)  # (M, H, N, d_head)
        ctx = ctx.transpose(1, 2).contiguous().view(M, N, self.d_model)
        out = self.resid_dropout(self.W_o(ctx))
        x = self.ln1(x + out)

        if self.use_ffn:
            x = self.ln2(x + self.ffn(x))

        return x


class GraphormerStack(nn.Module):
    """Straight stack of GraphormerLayers. M preserved throughout."""

    def __init__(self, n_layers, d_model, num_heads, d_ff=None, dropout=0.0,
                 edge_pe_mode='scalar', use_ffn=True):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphormerLayer(d_model, num_heads, d_ff=d_ff, dropout=dropout,
                            edge_pe_mode=edge_pe_mode, use_ffn=use_ffn)
            for _ in range(n_layers)
        ])

    def forward(self, x, edge_pe):
        for layer in self.layers:
            x = layer(x, edge_pe)
        return x
