# PEARL-Graphormer in HoloGNN — Implementation Plan

## Goal

Combine HoloGNN's pretrain → lightweight-adapt structure with PEARL positional encodings and a Graphormer-style transformer. Replace HoloGNN's 2-layer-GCN expansion map with: PEARL GNN (structural signal only) → Graphormer transformer over node features. Keep HoloGNN's tuple-product pooling and reduction map (one group for now — same as `Holo.forward` with `group_idx=None`).

Pretrain on one of `{node_pred, link_pred}` and adapt onto the other, freezing expansion + tuple encoder and training only a fresh MLP head.

## Directory

All new code under `graphormer/`. Nothing outside is modified.

```
graphormer/
├── __init__.py
├── pe.py                    # HoloPEARL — PEARL PE adapted to HoloGNN's adj_t
├── layers.py                # EdgePEEncoder, GraphormerLayer, GraphormerStack
├── models.py                # GraphormerHolo, PlanetoidGraphormerEncoder, GraphormerClassifier
├── main_planetoid.py        # pretrain + adapt script (Cora/Citeseer)
├── main_movielens.py        # pretrain + adapt script (MovieLens)
├── sweep_planetoid.py       # optional thin wrapper around main_planetoid.py
├── README.md                # flags + example invocations
└── implementation.md        # this file
```

Imports from parent are allowed (`utils`, `data_planetoid`, `data_movielens` are stable).

---

## File 1: `graphormer/pe.py`

Port `PEARLEmbedding` from `/graph_gen/pearl/pe.py` to HoloGNN's single-graph + `torch_sparse.SparseTensor` convention.

```python
class HoloPEARL(nn.Module):
    """PEARL PE: randn W → poly filter on sym-normalized Laplacian → MLP → GIN."""
    def __init__(self, mode='random', num_samples=20, k=8,
                 mlp_nlayers=1, mlp_hid=16, mlp_out=16,
                 gin_layers=3, gin_hidden=64, pe_dims=16,
                 activation='relu'):
```

**Modes**: `{random, basis}` only. Default `random`. No `binary`.

**`forward(adj_t) → (M, N, pe_dims)`**:
1. `adj_t` is already `D^{-1/2} A D^{-1/2}` in HoloGNN. Build Laplacian implicitly: `L @ x ≡ x − adj_t.matmul(x)`.
2. `W = randn(N, M)` (random) or `eye(N)` (basis, M = N).
3. Polynomial filter: stack `[W, L@W, L²@W, ..., L^(K-1)@W]` → `(N, M, K)`.
4. Optional MLP on K dim with BatchNorm → `(N, M, mlp_out)`.
5. `DenseGIN` ported from `/graph_gen/pearl/pe.py`, using `adj_t.matmul` for the propagation step → `(N, M, pe_dims)`.
6. Permute → `(M, N, pe_dims)`.

No `frozen_random_breakings`. `W` is sampled fresh every forward pass.

---

## File 2: `graphormer/layers.py`

```python
class EdgePEEncoder(nn.Module):
    """PEARL PE → attention bias. No averaging over M — keep per-sample."""
    def __init__(self, pe_dims, num_heads, mode='scalar', mlp_hidden=64):
```

**`forward(pe) → edge_pe`**:
- Input: `pe (M, N, pe_dims)`.
- `mode='scalar'`: `pe @ pe.transpose(-1, -2)` → `(M, N, N)`.
- `mode='mlp'`: pairwise concat `(M, N, N, 2·pe_dims)` → MLP → `(M, N, N, num_heads)`.
- No averaging over M. Contrast with `/graph_gen/pearl/model_graphformer.py` which collapses M here.

```python
class GraphormerLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.0,
                 edge_pe_mode='scalar', use_ffn=True):
```

**`forward(x, edge_pe) → (M, N, d_model)`**:
- `x (M, N, d_model)`, `edge_pe (M, N, N)` or `(M, N, N, H)` or `None`.
- M-batched multi-head self-attention. Q/K/V linear projections.
- Scores `= Q @ K^T / sqrt(d_k)`, `+ edge_pe.unsqueeze(1)` (scalar) or `+ edge_pe.permute(0, 3, 1, 2)` (mlp), softmax over last dim.
- Output projection, residual, LayerNorm.
- FFN sublayer: `Linear(d → 4d) → GELU → Dropout → Linear(4d → d)`, residual, LayerNorm. On by default (`use_ffn=True`).

```python
class GraphormerStack(nn.Module):
    def __init__(self, n_layers, d_model, num_heads, dropout=0.0,
                 edge_pe_mode='scalar', use_ffn=True):
```

**`forward(x, edge_pe) → (M, N, d_model)`**: straight stack, M preserved throughout.

---

## File 3: `graphormer/models.py`

```python
class GraphormerHolo(nn.Module):
    """Drop-in replacement for Holo as the tuple encoder."""
    def __init__(self, *, pearl: HoloPEARL, transformer: GraphormerStack,
                 node_in_dim, d_model, pe_injection='bias',
                 edge_pe_encoder: EdgePEEncoder | None):
```

**`forward(X, adj_t, tuples_coo, group_idx=None) → (k_tuples, d_model · L)`**:

1. `pe = self.pearl(adj_t)` → `(M, N, pe_dims)`.
2. If `pe_injection == 'bias'`:
   - `edge_pe = self.edge_pe_encoder(pe)` → `(M, N, N[, H])`.
   - `H = self.x_proj(X)` → `(N, d_model)`; `H = H.unsqueeze(0).expand(M, -1, -1)` → `(M, N, d_model)`.
3. Elif `pe_injection == 'concat'`:
   - `edge_pe = None`.
   - `X_rep = X.unsqueeze(0).expand(M, -1, -1)` → `(M, N, d_x)`.
   - `H = self.x_pe_proj(torch.cat([X_rep, pe], dim=-1))` → `(M, N, d_model)`.
4. `H = self.transformer(H, edge_pe)` → `(M, N, d_model)`.
5. `H = self.ln(H)` (parity with `Holo.ln`).
6. Tuple product: `set_of_link_repr = H[:, tuples_coo].prod(dim=1)` → `(M, k_tuples, d_model)`.
7. Reduction:
   - `group_idx is None`: `link_repr = set_of_link_repr.mean(0, keepdim=True)` → `(1, k_tuples, d_model)`.
   - Else: `torch_scatter.scatter(..., group_idx, 0, reduce='mean')` → `(L, k_tuples, d_model)`. Kept for future; unused at L=1.
8. `return link_repr.transpose(0, 1).flatten(1, 2)` → `(k_tuples, d_model · L)`.

```python
class PlanetoidGraphormerEncoder(nn.Module):
    """Since PEARL provides all structural signal, this is effectively identity."""
    def forward(self, data, tuples_coo):
        return data.x, tuples_coo
```

```python
class GraphormerClassifier(nn.Module):
    """Mirror of Classifier in parent models.py.
    Same API: (data_encoder, tuple_encoder=GraphormerHolo, mlp head).
    Supports train_head_only=True for adaptation."""
```

For MovieLens: reuse parent `MovieLensEncoder` (which produces typed user/movie embeddings via `BipartiteSAGEEncoder`) as `data_encoder`, then `GraphormerHolo` as `tuple_encoder`. PEARL alone cannot recover the bipartite typed signal, so SAGE stays. Stripping SAGE is a later follow-up.

---

## File 4: `graphormer/main_planetoid.py`

Clone of parent `main_planetoid.py` with these swaps:
- `data_encoder = PlanetoidGraphormerEncoder(...)` (replaces `PlanetoidEncoder`).
- Build `HoloPEARL`, `EdgePEEncoder` (only if `pe_injection == 'bias'`), `GraphormerStack`, wrap in `GraphormerHolo`.
- `tuple_encoder = GraphormerHolo(...)` (replaces `Holo`).
- `classifier = GraphormerClassifier(...)`.

Everything else unchanged: data loading, `{node_pred, link_pred}` tasks, training loop, metrics, wandb logging, checkpointing.

**Pretrain → adapt flow** (mirrors parent `main_planetoid.py`):

1. **Pretrain** on task A: `--task {node_pred | link_pred} --from_scratch`. Save checkpoint.
2. **Adapt** on task B: `--task {other} --from <ckpt_path>`. Load checkpoint, freeze `data_encoder + tuple_encoder` via `train_head_only=True`, re-init MLP head, train only the head.
3. Run both directions: `node_pred → link_pred` and `link_pred → node_pred`.

**CLI flags** (on top of existing planetoid flags):

PEARL:
- `--pe_mode {random, basis}` (default `random`)
- `--pe_num_samples` (M; default 20)
- `--pe_k` (poly filter depth; default 8)
- `--pe_dims` (default 16)
- `--pe_mlp_nlayers` (default 1), `--pe_mlp_hid` (default 16), `--pe_mlp_out` (default 16)
- `--pe_gin_layers` (default 3), `--pe_gin_hidden` (default 64)

Graphormer:
- `--gf_n_layers` (default 2)
- `--gf_num_heads` (default 4)
- `--gf_d_model` (default 64)
- `--gf_dropout` (default 0.0)
- `--gf_no_ffn` (bool; default False = FFN on)
- `--pe_injection {bias, concat}` (default `bias`)
- `--edge_pe_mode {scalar, mlp}` (default `scalar`; ignored if `pe_injection=concat`)

---

## File 5: `graphormer/main_movielens.py`

Clone of parent `main_movielens.py`. Keep `MovieLensEncoder` (with `BipartiteSAGEEncoder`) as `data_encoder`; replace `Holo` with `GraphormerHolo` as `tuple_encoder`. Same CLI additions as planetoid.

---

## File 6: `graphormer/sweep_planetoid.py` (optional)

Thin wrapper matching `sweep_planetoid.py` style in `/graph_gen/pearl/holognn/`. Iterates over `(dataset, task_pair, seed, lr, M, pe_dims, gf_n_layers, pe_injection, edge_pe_mode)` and shells out to `main_planetoid.py`. Skip if ad-hoc sweeps preferred.

---

## File 7: `graphormer/README.md`

Short doc: what this is, how it differs from parent HoloGNN, flag reference, the two example invocations below.

---

## Shape contract (reference)

Cora defaults: `N=2708, d_x=1433, M=20, K=8, p=16, d=64, H=4, T=2, k=1024`.

| Stage | Shape | M |
|---|---|---|
| `X` | `(N, d_x) = (2708, 1433)` | absent |
| PEARL `W` | `(N, M) = (2708, 20)` | created |
| Poly filter | `(N, M, K) = (2708, 20, 8)` | present |
| PEARL MLP + GIN | `(M, N, p) = (20, 2708, 16)` | present |
| Edge PE (scalar) | `(M, N, N) = (20, 2708, 2708)` | present |
| `Linear(X)` broadcast (bias mode) | `(M, N, d) = (20, 2708, 64)` (view) | present (free) |
| After Graphormer stack | `(M, N, d) = (20, 2708, 64)` | present |
| Tuple product | `(M, k, d) = (20, 1024, 64)` | present |
| **Reduction (mean over M)** | `(1, k, d)` | **collapsed here** |
| MLP head | `(k, C)` | absent |

M lives only from PEARL sampling through tuple product. Collapsed exactly once, in the reduction map.

---

## Design notes

### M axis lifetime

- Created in PEARL step 2 (`W` has shape `(N, M)`).
- Preserved through poly filter, PEARL MLP, PEARL GIN, edge PE encoder, transformer stack, and tuple product.
- Collapsed only in the reduction map (`mean(0, keepdim=True)` for one group, `scatter_mean` with `group_idx` for multi-group).

### Why X has no M axis until broadcast

`X` is the raw dataset node-feature tensor `(N, d_x)`. Node features don't depend on which random PEARL sample you drew — M is a PEARL-side concept. At the transformer boundary, X is broadcast to `(M, N, d)` via `.expand` (a view, not a memory copy) so the M-varying edge-PE bias can produce M different attention outputs. Diversity across M enters through the bias (in `bias` mode) or through the concat (in `concat` mode); X by itself is identical across M slices.

### No frozen PE

PEARL's design expects `W` resampled every forward pass; the model is trained to be approximately invariant across samples, and averaging over `M` samples gives the variance-reduction. With `M=20`, the MC mean is stable enough that the frozen MLP head sees consistent tuple reps during adaptation. If bit-exact determinism is needed later, add a `--frozen_pearl` flag; not in v1.

---

## Non-goals (explicit)

- No multi-group reduction map (one group, L=1; scatter code kept for future).
- No restriction of M when transformer is on.
- No `frozen_random_breakings` / `frozen_pearl`.
- No changes to parent `models.py`, `main_planetoid.py`, `main_movielens.py`, `utils.py`, or `reproduction_out/`.
- No adaptation-time expansion replacement — same expansion for pretrain and adapt, `train_head_only=True` during adapt.
- No `binary` PEARL mode.
- No `pe_injection='both'`.

---

## First validation milestone

One sanity run before any sweep:

```
python -m graphormer.main_planetoid \
  --dataset Cora --task link_pred --from_scratch \
  --pe_mode random --pe_num_samples 20 --pe_k 8 --pe_dims 16 \
  --gf_n_layers 2 --gf_num_heads 4 --gf_d_model 64 \
  --pe_injection bias --edge_pe_mode scalar \
  --epochs 200 --seed 42 --save_ckpt cora_link_gf.pt

python -m graphormer.main_planetoid \
  --dataset Cora --task node_pred --from cora_link_gf.pt \
  --pe_mode random --pe_num_samples 20 --pe_k 8 --pe_dims 16 \
  --gf_n_layers 2 --gf_num_heads 4 --gf_d_model 64 \
  --pe_injection bias --edge_pe_mode scalar \
  --epochs 200 --seed 42
```

**Pass criteria**:
- Pretrain link-pred AUC on Cora ≥ 0.85.
- Adapt node-pred accuracy ≥ 60% (ideally ≥ HoloGNN's reported Cora adapt number).
- Runs to completion without OOM at `(M=20, d=64, N=2708)`.

If pass, move to sweeps over `M`, `pe_injection`, `edge_pe_mode`, `gf_n_layers`, `pe_dims`.
