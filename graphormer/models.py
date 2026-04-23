"""GraphormerHolo: HoloGNN expansion map replaced by PEARL + Graphormer transformer.

API parity with parent `Holo` and `Classifier` (see ../models.py):
  - GraphormerHolo.forward(X, adj_t, tuples_coo, group_idx=None) -> (k_tuples, d_model * L)
  - GraphormerClassifier mirrors Classifier, same adapt-time freezing via `train_head_only`.
"""

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch_scatter
from torch_geometric.nn import MLP

from graphormer.layers import EdgePEEncoder, GraphormerStack
from graphormer.pe import HoloPEARL


class GraphormerHolo(nn.Module):
    """Drop-in replacement for `Holo` as the tuple encoder.

    Expansion: PEARL PE -> (optional) edge PE bias -> Graphormer transformer.
    Tuple pool: product over tuple positions.
    Reduction: mean over M (one group; scatter-mean if group_idx is supplied).
    """

    def __init__(
        self,
        *,
        pearl: HoloPEARL,
        transformer: GraphormerStack,
        node_in_dim: int,
        d_model: int,
        pe_injection: Literal['bias', 'concat'] = 'bias',
        edge_pe_encoder: Optional[EdgePEEncoder] = None,
    ):
        super().__init__()
        if pe_injection not in ('bias', 'concat'):
            raise ValueError(
                f"pe_injection must be 'bias' or 'concat', got {pe_injection!r}"
            )

        self.pearl = pearl
        self.transformer = transformer
        self.pe_injection = pe_injection
        self.d_model = d_model

        if pe_injection == 'bias':
            if edge_pe_encoder is None:
                raise ValueError("pe_injection='bias' requires an edge_pe_encoder")
            self.edge_pe_encoder = edge_pe_encoder
            self.x_proj = nn.Linear(node_in_dim, d_model)
            self.x_pe_proj = None
        else:  # concat
            self.edge_pe_encoder = None
            self.x_proj = None
            self.x_pe_proj = nn.Linear(node_in_dim + pearl.pe_dims, d_model)

        self.ln = nn.LayerNorm(d_model)

    def forward(self, X, adj_t, tuples_coo, group_idx=None):
        """
        X:          (N, node_in_dim)
        adj_t:      torch_sparse.SparseTensor (N, N)
        tuples_coo: (T, k_tuples) int indices into N
        group_idx:  (M,) optional; default None -> single-group mean
        Returns:    (k_tuples, d_model * L)   with L = 1 when group_idx is None
        """
        pe = self.pearl(adj_t)  # (M, N, pe_dims)
        M = pe.size(0)

        if self.pe_injection == 'bias':
            edge_pe = self.edge_pe_encoder(pe)  # (M, N, N) or (M, N, N, H)
            h = self.x_proj(X)                  # (N, d_model)
            h = h.unsqueeze(0).expand(M, -1, -1)  # (M, N, d_model) view
        else:  # concat
            edge_pe = None
            X_rep = X.unsqueeze(0).expand(M, -1, -1)  # (M, N, node_in_dim) view
            h = self.x_pe_proj(torch.cat([X_rep, pe], dim=-1))  # (M, N, d_model)

        h = self.transformer(h, edge_pe)  # (M, N, d_model)
        h = self.ln(h)

        # Tuple product pool. tuples_coo: (T, k). Result: (M, T, k, d) -> prod over T.
        set_of_link_repr = h[:, tuples_coo].prod(dim=1)  # (M, k, d_model)

        if group_idx is not None:
            link_repr = torch_scatter.scatter(
                set_of_link_repr, group_idx, 0, reduce="mean"
            )
        else:
            link_repr = set_of_link_repr.mean(0, keepdim=True)  # (1, k, d_model)

        return link_repr.transpose(0, 1).flatten(1, 2)  # (k, d_model * L)


class PlanetoidGraphormerEncoder(nn.Module):
    """Identity encoder.

    PEARL (inside GraphormerHolo) provides all structural signal, so node
    features pass through unchanged and structure is injected via the
    transformer's edge-PE bias (or PE-feature concat).
    """

    def __init__(self):
        super().__init__()

    def forward(self, data, tuples_coo):
        return data.x, tuples_coo


class GraphormerClassifier(nn.Module):
    """Mirror of parent `Classifier`. Same adapt-time behavior via train_head_only."""

    def __init__(
        self,
        data_encoder,
        tuple_encoder,
        in_dim,
        out_dim,
        linear_classifier=False,
        train_head_only=False,
    ):
        super().__init__()
        self.data_encoder = data_encoder
        self.tuple_encoder = tuple_encoder
        self.mlp = (
            MLP([in_dim, in_dim, out_dim], norm=None, dropout=0.0)
            if not linear_classifier
            else nn.Linear(in_dim, out_dim)
        )
        self.train_head_only = train_head_only

    def forward(self, data, tuples_coo, adj_t):
        with torch.set_grad_enabled(not self.train_head_only and self.training):
            X, tuples_coo = self.data_encoder(data, tuples_coo)
            X = self.tuple_encoder(X, adj_t, tuples_coo)
        return self.mlp(X)
