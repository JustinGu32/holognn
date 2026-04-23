# PEARL-Graphormer in HoloGNN

Combines HoloGNN's pretrain → lightweight-adapt pipeline with PEARL positional encodings and a Graphormer-style transformer. Replaces HoloGNN's 2-layer-GCN expansion map with: PEARL GNN (structural signal) → transformer over node features with a per-sample edge-PE attention bias. HoloGNN's tuple-product pooling + reduction map is preserved (one group, equivalent to `mean(0)` over the PEARL sample axis `M`).

See `implementation.md` for the full design doc.

## Files

| File | Purpose |
|---|---|
| `pe.py` | `HoloPEARL` — PEARL PE adapted to HoloGNN's `adj_t` |
| `layers.py` | `EdgePEEncoder`, `GraphormerLayer`, `GraphormerStack` |
| `models.py` | `GraphormerHolo`, `PlanetoidGraphormerEncoder`, `GraphormerClassifier` |
| `main_planetoid.py` | Pretrain + adapt on Cora/Citeseer/PubMed |
| `main_movielens.py` | Pretrain + adapt on MovieLens |

Run from the parent directory so imports (`data_planetoid`, `utils`, `models`) resolve.

## Quick start (Cora, pretrain link → adapt node)

Pretrain on link prediction:

```bash
python -m graphormer.main_planetoid \
  --dataset_name cora --task link_pred \
  --pe_mode random --pe_num_samples 20 --pe_k 8 --pe_dims 16 \
  --gf_n_layers 2 --gf_num_heads 4 --gf_d_model 64 \
  --pe_injection bias --edge_pe_mode scalar \
  --n_epochs 200 --seed 42
```

Adapt to node prediction, reusing the pretrained expansion (freezes `data_encoder` + `tuple_encoder`, trains MLP head only):

```bash
python -m graphormer.main_planetoid \
  --dataset_name cora --task node_pred \
  --pretrained_path path/to/graphormer-link_pred.pt \
  --pe_mode random --pe_num_samples 20 --pe_k 8 --pe_dims 16 \
  --gf_n_layers 2 --gf_num_heads 4 --gf_d_model 64 \
  --pe_injection bias --edge_pe_mode scalar \
  --n_epochs 200 --seed 42
```

The checkpoint path is printed by wandb at pretrain time (under `wandb.run.dir`). PEARL / Graphormer flags must match across pretrain and adapt so shapes line up.

## Flag reference

### PEARL
- `--pe_mode {random, basis}`: sampling of `W`. Default `random`. `basis` sets `M = N` (expensive for large graphs — skip for Cora-scale).
- `--pe_num_samples` (`M`): number of PE samples. Default `20`.
- `--pe_k`: polynomial filter depth. Default `8`.
- `--pe_dims`: output PE dimension. Default `16`.
- `--pe_mlp_nlayers`, `--pe_mlp_hid`, `--pe_mlp_out`: filter-coefficient MLP. Defaults `1, 16, 16`.
- `--pe_gin_layers`, `--pe_gin_hidden`: GIN aggregator. Defaults `3, 64`.

### Graphormer
- `--gf_n_layers`: transformer depth. Default `2`.
- `--gf_num_heads`: attention heads. Default `4`.
- `--gf_d_model`: model width. Default `64` (must be divisible by `--gf_num_heads`).
- `--gf_dropout`: attention + residual dropout. Default `0.0`.
- `--gf_no_ffn`: disable FFN sublayer. Default FFN on.
- `--pe_injection {bias, concat}`: how PE enters the transformer. Default `bias`.
- `--edge_pe_mode {scalar, mlp}`: attention-bias parametrization. Default `scalar`. Ignored when `--pe_injection concat`.

### Training / adapt
- `--task {node_pred, link_pred}` (Planetoid) / one of `{user_movie, movie_movie, user_movie_user, user_movie_movie}` (MovieLens).
- `--pretrained_path <ckpt.pt>`: if set, freezes expansion + tuple encoder, re-inits and trains only the MLP head.
- `--seed`, `--n_epochs`, `--lr`, `--batch_size`, `--linear_classifier`.

## M-axis lifetime (reference)

`M` is created by PEARL's random sampling, kept alive through the polynomial filter, PE MLP, PE GIN, edge-PE encoder, transformer stack, and tuple product, and collapsed **only** by the reduction map in `GraphormerHolo.forward` (`mean(0)` when `group_idx is None`). See `implementation.md` for shape tables.

## Notes / caveats

- `HoloPEARL` uses HoloGNN's pre-normalized `adj_t` (gcn-normalized with self-loops) for both the polynomial filter and the GIN aggregation. Original PEARL uses raw binary `A` for the GIN and builds the Laplacian from unnormalized `A`; the HoloGNN-adapted version is a small simplification that matches the surrounding convention.
- Edge-PE bias is `(M, N, N)` scalar or `(M, N, N, H)` per-head. Memory is `M · N²` or `M · N² · H`. At Cora (`N=2708, M=20`), scalar bias is ~600 MB fp32 — fine. Watch OOM at larger `M` / `N` / datasets.
- No `frozen_random_breakings` / `frozen_pearl`. `W` is resampled every forward pass; PEARL's statistical invariance plus `M`-averaging give stable reps.
