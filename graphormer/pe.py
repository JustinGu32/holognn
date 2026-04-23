"""PEARL positional encoding adapted to HoloGNN's single-graph `adj_t` convention.

Ported from /graph_gen/pearl/pe.py. Key differences:
  - Single graph (no batch axis), so `adj_t` is a torch_sparse.SparseTensor.
  - `adj_t` is already gcn-normalized with self-loops (HoloGNN convention). We build
    the Laplacian operator implicitly as `L @ x = x - adj_t @ x` and reuse `adj_t`
    for the GIN aggregation, matching HoloGNN's practice of using the normalized
    adjacency throughout.
  - Only `random` and `basis` sampling modes (no `binary`).
  - No frozen-buffer mode; `W` is sampled fresh every forward pass.
"""

import torch
import torch.nn as nn


class DenseGINLayer(nn.Module):
    """GIN aggregation over (N, M, D) features using HoloGNN's sparse adj_t."""

    def __init__(self, in_dims, out_dims, mlp_hidden=None):
        super().__init__()
        if mlp_hidden is None:
            mlp_hidden = out_dims
        self.eps = nn.Parameter(torch.randn(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dims, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, out_dims),
        )
        self._out_dims = out_dims

    def forward(self, adj_t, X):
        """
        adj_t: SparseTensor (N, N)
        X:     (N, M, D_in)
        Returns: (N, M, D_out)
        """
        N, M, D = X.shape
        S = adj_t.matmul(X.reshape(N, M * D)).reshape(N, M, D)
        Z = (1 + self.eps) * X + S
        Z = self.mlp(Z.reshape(-1, D)).reshape(N, M, self._out_dims)
        return Z


class DenseGIN(nn.Module):
    """Stack of DenseGINLayers with optional batch norm between layers."""

    def __init__(self, n_layers, in_dims, hidden_dims, out_dims, bn=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.bn = bn
        if bn:
            self.batch_norms = nn.ModuleList()
        for i in range(n_layers - 1):
            self.layers.append(DenseGINLayer(
                in_dims if i == 0 else hidden_dims, hidden_dims,
                mlp_hidden=hidden_dims))
            if bn:
                self.batch_norms.append(nn.BatchNorm1d(hidden_dims))
        self.layers.append(DenseGINLayer(
            hidden_dims if n_layers > 1 else in_dims, out_dims,
            mlp_hidden=hidden_dims))

    def forward(self, adj_t, X):
        for i, layer in enumerate(self.layers):
            X = layer(adj_t, X)
            if self.bn and i < len(self.layers) - 1:
                shape = X.shape
                X = self.batch_norms[i](X.reshape(-1, shape[-1])).reshape(shape)
        return X


class HoloPEARL(nn.Module):
    """PEARL PE: randn W -> poly filter on normalized Laplacian -> MLP -> GIN.

    forward(adj_t) -> (M, N, pe_dims)
    """

    def __init__(self, mode='random', num_samples=20, k=8,
                 mlp_nlayers=1, mlp_hid=16, mlp_out=16,
                 gin_layers=3, gin_hidden=64, pe_dims=16,
                 activation='relu'):
        super().__init__()
        if mode not in ('random', 'basis'):
            raise ValueError(f"mode must be 'random' or 'basis', got {mode!r}")
        self.mode = mode
        self.num_samples = num_samples
        self.k = k
        self.mlp_nlayers = mlp_nlayers
        self.pe_dims = pe_dims

        if mlp_nlayers > 0:
            if mlp_nlayers == 1:
                assert mlp_hid == mlp_out, "For 1-layer MLP, mlp_hid must equal mlp_out"
            self.filter_layers = nn.ModuleList([
                nn.Linear(k if i == 0 else mlp_hid,
                          mlp_hid if i < mlp_nlayers - 1 else mlp_out)
                for i in range(mlp_nlayers)
            ])
            self.filter_norms = nn.ModuleList([
                nn.BatchNorm1d(mlp_hid if i < mlp_nlayers - 1 else mlp_out)
                for i in range(mlp_nlayers)
            ])
            gin_in = mlp_out
        else:
            gin_in = k

        self.activation = nn.ReLU() if activation == 'relu' else nn.SiLU()
        self.gin = DenseGIN(gin_layers, gin_in, gin_hidden, pe_dims)

    def _poly_filter(self, adj_t, W):
        """Build [W, L@W, L^2@W, ..., L^(k-1)@W].

        Laplacian is implicit: L @ x = x - adj_t @ x (adj_t is gcn-normalized
        with self-loops in HoloGNN's convention, so this is a slight variant of
        I - D^{-1/2} A D^{-1/2}, but serves the same role as a graph-frequency
        operator for the polynomial filter).
        """
        out = W  # (N, M)
        w_list = [out.unsqueeze(-1)]  # (N, M, 1)
        for _ in range(self.k - 1):
            out = out - adj_t.matmul(out)  # L @ out
            w_list.append(out.unsqueeze(-1))
        return torch.cat(w_list, dim=-1)  # (N, M, k)

    def forward(self, adj_t):
        N = adj_t.sparse_sizes()[0]
        device = next(self.parameters()).device

        if self.mode == 'random':
            W = torch.randn(N, self.num_samples, device=device)
        else:  # basis: M = N, W = I_N (warning: memory blows up for large N)
            W = torch.eye(N, device=device)

        X = self._poly_filter(adj_t, W)  # (N, M, k)

        if self.mlp_nlayers > 0:
            for i, (layer, bn) in enumerate(zip(self.filter_layers, self.filter_norms)):
                X = layer(X)
                if i < self.mlp_nlayers - 1:
                    shape = X.shape
                    X = bn(X.reshape(-1, shape[-1])).reshape(shape)
                    X = self.activation(X)

        X = self.gin(adj_t, X)  # (N, M, pe_dims)
        return X.permute(1, 0, 2).contiguous()  # (M, N, pe_dims)
