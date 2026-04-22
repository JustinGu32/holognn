from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
import torch_scatter
from torch.nn import Embedding, Linear
from torch_geometric.data import Data
from torch_geometric.nn import MLP, GCNConv, SAGEConv
from utils import tied_topk_indices


class PowerMethod(torch.nn.Module):
    """Symmetry breaking model using the power method."""

    def __init__(self, k, out_dim):
        super().__init__()
        self.k = k
        self.out_dim = out_dim

    def forward(self, v0, adj_t):
        v = v0
        for _ in range(self.k):
            v = adj_t.matmul(v)
        return v


class SymmetryBreakingGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(
            in_channels, hidden_channels, normalize=False
        )  # Note: This assumes the adj matrix is normalized
        self.conv2 = GCNConv(hidden_channels, hidden_channels, normalize=False)
        self.out_dim = hidden_channels

    def forward(self, v0, adj_t):
        x = self.conv1(v0, adj_t).relu()
        return self.conv2(x, adj_t)


class _PearlProcessorBase(torch.nn.Module):
    """Shared backbone for PEARL-style processors.

    Pre-projects dim -> hidden_dim, runs n_layers of graph-conv with batch norm
    and residual skips (as in PEARL paper's implementation details), then
    post-projects hidden_dim -> dim (shape-preserving).
    Subclasses define `_make_layer(hidden_dim)`.
    """

    def __init__(self, dim, hidden_dim, n_layers, use_bn=True, use_residual=True):
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.pre = torch.nn.Linear(dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, dim)
        self.use_bn = use_bn
        self.use_residual = use_residual
        self.convs = torch.nn.ModuleList(
            [self._make_layer(hidden_dim) for _ in range(n_layers)]
        )
        self.bns = torch.nn.ModuleList(
            [torch.nn.BatchNorm1d(hidden_dim) if use_bn else torch.nn.Identity()
             for _ in range(n_layers)]
        )

    def _make_layer(self, hidden_dim):
        raise NotImplementedError

    def forward(self, x, adj_t):
        # x: (M, N, dim). Shape-preserving output: (M, N, dim).
        h = self.pre(x)
        for conv, bn in zip(self.convs, self.bns):
            identity = h
            h = conv(h, adj_t)
            if self.use_bn:
                shape = h.shape
                h = bn(h.reshape(-1, shape[-1])).reshape(shape)
            h = h.relu()
            if self.use_residual:
                h = h + identity
        return self.post(h)


class PearlGCNProcessor(_PearlProcessorBase):
    """GCN-backbone PEARL processor."""

    def _make_layer(self, hidden_dim):
        return GCNConv(hidden_dim, hidden_dim, normalize=False)


class PearlGINProcessor(_PearlProcessorBase):
    """GIN-backbone PEARL processor. Each GINConv uses a 2-layer MLP."""

    def _make_layer(self, hidden_dim):
        from torch_geometric.nn import GINConv
        mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
        )
        return GINConv(mlp, train_eps=True)


class ProductTupleEncoder(torch.nn.Module):
    """A baseline tuple encoder that takes the element-wise product of node embeddings."""

    def __init__(self):
        super().__init__()

    def forward(self, X, adj_t, tuples_coo, **kwargs):
        return X[tuples_coo].prod(dim=0)


class Classifier(torch.nn.Module):
    """A wrapper module combining a data encoder, tuple encoder, and MLP head."""

    def __init__(
        self,
        data_encoder,
        tuple_encoder,
        in_dim,
        out_dim,
        linear_classifier,
        train_head_only=False,
    ):
        super().__init__()
        self.data_encoder = data_encoder
        self.tuple_encoder = tuple_encoder
        self.mlp = (
            MLP([in_dim, in_dim, out_dim], norm=None, dropout=0.0)
            if not linear_classifier
            else Linear(in_dim, out_dim)
        )
        self.train_head_only = train_head_only

    def forward(self, data, tuples_coo, adj_t):
        with torch.set_grad_enabled(not self.train_head_only and self.training):
            X, tuples_coo = self.data_encoder(data, tuples_coo)
            X = self.tuple_encoder(X, adj_t, tuples_coo)
        return self.mlp(X)


class Holo(torch.nn.Module):
    """The Holo-GNN tuple encoder using symmetry breaking."""

    def __init__(self, *, n_breakings: int, symmetry_breaking_model,
                 random_breakings: bool = False, random_dim: int = 1,
                 pearl_processor=None,
                 random_breakings_mode: str = "dense",
                 frozen_random_breakings: bool = False):
        super().__init__()
        self.n_breakings = n_breakings  # acts as M in the random variant
        self.symmetry_breaking_model = symmetry_breaking_model
        self.random_breakings = random_breakings
        self.random_dim = random_dim  # k: dim of the per-node random vector
        self.pearl_processor = pearl_processor  # optional nn.Module applied to raw randn
        if random_breakings_mode not in ("dense", "sparse_topk"):
            raise ValueError(f"random_breakings_mode must be 'dense' or 'sparse_topk', got {random_breakings_mode!r}")
        self.random_breakings_mode = random_breakings_mode
        self.frozen_random_breakings = frozen_random_breakings

        self.ln = torch.nn.LayerNorm(symmetry_breaking_model.out_dim)

    def get_nodes_to_break(self, adj_t, n_breakings=8):
        node_degrees = adj_t.sum(-1)
        return tied_topk_indices(node_degrees, k=n_breakings)

    def _get_random_breakings(self, X, adj_t):
        M, N, k = self.n_breakings, X.size(0), self.random_dim
        if self.random_breakings_mode == "sparse_topk":
            break_node_indices = self.get_nodes_to_break(adj_t, n_breakings=M)
            L = break_node_indices.size(0)  # ≥ M when tied_topk expands the boundary
            if self.frozen_random_breakings:
                if not hasattr(self, "frozen_breakings"):
                    vecs = torch.randn(L, 1, k, device=X.device, dtype=X.dtype)
                    self.register_buffer("frozen_breakings", vecs)
                random_vecs = self.frozen_breakings
                if random_vecs.size(0) != L:
                    # Pretrain and adapt adj_t differ in boundary ties; pad or truncate.
                    buf_L = random_vecs.size(0)
                    if L < buf_L:
                        random_vecs = random_vecs[:L]
                    else:
                        extra = torch.randn(L - buf_L, 1, k, device=X.device, dtype=X.dtype)
                        random_vecs = torch.cat([random_vecs, extra], dim=0)
            else:
                random_vecs = torch.randn(L, 1, k, device=X.device, dtype=X.dtype)
            mask = F.one_hot(break_node_indices, N).unsqueeze(-1).to(X.dtype)  # (L, N, 1)
            return mask * random_vecs  # (L, N, k), nonzero only at selected positions
        # dense
        if self.frozen_random_breakings:
            if not hasattr(self, "frozen_breakings"):
                vecs = torch.randn(M, N, k, device=X.device, dtype=X.dtype)
                self.register_buffer("frozen_breakings", vecs)
            return self.frozen_breakings
        return torch.randn(M, N, k, device=X.device, dtype=X.dtype)

    def forward(self, X, adj_t, tuples_coo, group_idx=None):
        if self.random_breakings:
            breakings = self._get_random_breakings(X, adj_t)
            if self.pearl_processor is not None:
                breakings = self.pearl_processor(breakings, adj_t)
        else:
            break_node_indices = self.get_nodes_to_break(
                adj_t, n_breakings=self.n_breakings
            )
            breakings = F.one_hot(break_node_indices, X.size(0)).unsqueeze(-1)
        holo_repr = self.symmetry_breaking_model(
            torch.cat(
                (
                    X.unsqueeze(0).repeat(breakings.size(0), 1, 1),
                    breakings,
                ),
                dim=-1,
            ),
            adj_t,
        )  # (t, n, f), where n includes both movies and users
        holo_repr = self.ln(holo_repr)

        set_of_link_repr = holo_repr[:, tuples_coo].prod(dim=1)  # (t, k, f)

        if group_idx is not None:
            link_repr = torch_scatter.scatter(
                set_of_link_repr, group_idx, 0, reduce="mean"
            )
        else:
            link_repr = set_of_link_repr.mean(0, keepdim=True)  # (l=1, k, f)

        return link_repr.transpose(0, 1).flatten(1, 2)  # (k, f*l)


# =================================================================================
# MovieLens-Specific Modules
# =================================================================================
class BipartiteSAGEEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)
        self.conv3 = SAGEConv((-1, -1), hidden_channels)
        self.lin1 = Linear(hidden_channels, out_channels)
        self.lin2 = Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        user_x = self.conv1(
            (x_dict["movie"], x_dict["user"]),
            edge_index_dict[("movie", "rev_rates", "user")],
        ).relu()

        movie_x = self.conv2(
            (user_x, x_dict["movie"]),
            edge_index_dict[("user", "rates", "movie")],
        ).relu()

        user_x = self.conv3(
            (movie_x, user_x),
            edge_index_dict[("movie", "rev_rates", "user")],
        ).relu()

        return {"user": self.lin1(user_x), "movie": self.lin2(movie_x)}


class SAGEEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x


class MovieLensEncoder(torch.nn.Module):
    def __init__(
        self,
        metadata,
        hidden_channels,
        out_channels,
        *,
        relation_schema: Sequence[Literal["user", "movie"]],
    ):
        super().__init__()
        self.user_emb = Embedding(1, hidden_channels)
        self.gnn_encoder = BipartiteSAGEEncoder(hidden_channels, out_channels)
        # self.gnn_encoder = to_hetero(
        #     SAGEEncoder(hidden_channels, out_channels), metadata
        # )
        self.relation_schema = relation_schema

    def forward(self, data, tuples_coo) -> tuple[Data, torch.Tensor]:
        assert len(self.relation_schema) == tuples_coo.size(0)
        x_dict, edge_index_dict = data.x_dict, data.edge_index_dict
        n_users = x_dict["user"].size(0)

        z_dict = {}
        x_dict["user"] = self.user_emb.weight.repeat((n_users, 1))
        z_dict = self.gnn_encoder(x_dict, edge_index_dict)
        X = torch.vstack((z_dict["user"], z_dict["movie"]))

        new_entity_index = []
        for entity, entity_index in zip(self.relation_schema, tuples_coo):
            offset = 0 if entity == "user" else n_users
            new_entity_index.append(entity_index + offset)

        return X, torch.vstack(new_entity_index)


# =================================================================================
# Planetoid-Specific Modules
# =================================================================================
class GCNEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_layers,
        *,
        alpha=0.1,
        theta=0.5,
        shared_weights=True,
        dropout=0.0,
    ):
        super().__init__()

        self.convs = torch.nn.ModuleList()
        for layer in range(num_layers):
            self.convs.append(
                GCNConv(
                    in_channels,
                    hidden_channels,
                    normalize=False,
                )
            )
            in_channels = hidden_channels

        self.dropout = dropout

    def forward(self, x, adj_t):
        for conv in self.convs:
            x = F.dropout(x, self.dropout, training=self.training)
            x = conv(x, adj_t)
            x = x.relu()

        return F.dropout(x, self.dropout, training=self.training)


class PlanetoidEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_layers,
        dropout,
    ):
        super().__init__()
        self.gnn_encoder = GCNEncoder(
            in_channels, hidden_channels, num_layers, dropout=dropout
        )

    def forward(self, data, tuples_coo) -> tuple[Data, torch.Tensor]:
        x, adj_t = data.x, data.adj_t
        X = self.gnn_encoder(x, adj_t)
        return X, tuples_coo
