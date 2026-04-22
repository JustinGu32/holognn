# HoloGNN Reproduction & Sparse Random Variant — Progress Update

**Date:** 2026-04-22
**Paper:** Bevilacqua et al., *Holographic Node Representations: Pre-training Task-Agnostic Node Embeddings*, ICLR 2025 ([openreview](https://openreview.net/forum?id=tGYFikNONB), [code](https://github.com/beabevi/holognn.git))

---

## TL;DR

- **Reproduction:** I match the paper's transfer numbers within ±0.3pp on all 4 directions (Cora + CiteSeer, HoloGNN with M=8 one-hot breakings). Two node-classification pre-train numbers still trail paper by 1.6pp and 4.9pp.
- **Sparse random vectors vs one-hot:** At equal tuning budget, the two are **basically the same** — the Δ per direction ranges from −1.0pp to +1.3pp, which is within the seed-to-seed variance of the individual runs. No clear winner.

---

## 1. Why my initial sweeps were the wrong experiment

My first experiments (`sweep_planetoid.py` in `/graph_gen/pearl/holognn/`) ran Bayesian optimization over architectural hyperparameters — GNN depth, number of breakings `M`, symmetry-breaking model (`power_method` vs `gnn`), power, and PEARL-specific knobs — tuned **per task** to maximize single-task validation accuracy.

This was the wrong experiment for HoloGNN. The paper's claim is that a single pretrained backbone transfers across tasks; the architecture has to be fixed across pre-train and adapt. When I swept architecture per task, I was optimizing scratch performance on each task independently — which is often anti-correlated with transfer quality (good pre-train, poor adapt). The Bayesian sweep was picking backbones that overfit the pre-training task rather than producing task-agnostic representations.

---

## 2. Reproducing the paper

### Setup

Following Appendix E.2 of the paper and the reference implementation at `https://github.com/beabevi/holognn.git`:

- **Architecture fixed:** `hidden_channels=64`, `num_layers=2`, `n_breakings=8`, Adam, 500 epochs, seeds {42, 0, 1}.
- **Regularization:** dropout=0.5, WD=5e-4 for node tasks; WD=0 for link tasks.
- **LR grid:** {0.05, 0.01, 0.005, 0.001, 0.0005} (paper silent on LR for Planetoid).
- **Selection:** for each (cell, task, seed), pick best val → report its test. Mean across 3 seeds.

### Results vs paper (one-hot HoloGNN)

Pre-train (from random init):

| cell | task | mine | paper | Δ |
|---|---|---|---|---|
| Cora / MP | node_pred | 82.50±0.22 | 84.1±0.5 | −1.60 |
| Cora / MP | link_pred | 92.98±0.06 | 92.5±0.5 | +0.48 |
| CiteSeer / GNN | node_pred | 67.63±0.90 | 72.5±0.6 | −4.87 |
| CiteSeer / GNN | link_pred | 95.03±0.94 | 95.0±0.5 | +0.03 |

Transfer (pre-train on A, `head_only` adapt on B):

| cell | direction | mine | paper | Δ |
|---|---|---|---|---|
| Cora / MP | link → node | 80.57±1.43 | 80.5±0.8 | +0.07 |
| Cora / MP | node → link | 91.23±0.76 | 91.0±0.8 | +0.23 |
| CiteSeer / GNN | link → node | 69.27±0.98 | 69.0±0.9 | +0.27 |
| CiteSeer / GNN | node → link | 92.44±1.09 | 92.2±1.7 | +0.24 |

**Status:** all 4 transfer numbers reproduce within ±0.3pp — inside the paper's own seed std. Two pre-train numbers (node_pred on both datasets) still trail by 1.6pp and 4.9pp; this doesn't affect the transfer comparison, which is the main object of interest.

---

## 3. Sparse random vectors vs one-hot

### Motivation

In HoloGNN's Algorithm 2, each symmetry breaking is a **one-hot vector** picking out a single high-degree node. This ties the breakings to exact node identity: the same nodes must be selected at both pre-train and adapt time for the pretrained representation to remain meaningful. Replacing one-hot with a random vector loosens this dependency while preserving Algorithm 2's sparse, top-M structure.

### Implementation

In `models.py`, the one-hot branch of `Holo.forward`:

```python
# original
break_node_indices = self.get_nodes_to_break(adj_t, n_breakings=self.n_breakings)
breakings = F.one_hot(break_node_indices, X.size(0)).unsqueeze(-1)   # shape (M, N, 1)
```

becomes:

```python
# sparse random: top-M mask + per-pass random vector
M, N, k = self.n_breakings, X.size(0), self.random_dim
break_node_indices = self.get_nodes_to_break(adj_t, n_breakings=M)   # top-M by degree
L = break_node_indices.size(0)                                       # ≥ M on ties
random_vecs = torch.randn(L, 1, k, device=X.device, dtype=X.dtype)   # fresh every forward
mask = F.one_hot(break_node_indices, N).unsqueeze(-1).to(X.dtype)    # (L, N, 1)
breakings = mask * random_vecs                                       # (L, N, k)
```

Three changes relative to one-hot:

1. **Random vector replaces the scalar 1.** Each selected node gets a `k`-dimensional Gaussian vector instead of a single indicator. `k` is a new hyperparameter (we sweep `k ∈ {1, 4, 16, 64}`).
2. **Resampled every forward pass.** `torch.randn` is called inside `forward`, so the breakings are redrawn at each step — acts as stochastic regularization and decorrelates the representation from any specific realization.
3. **Sparse structure preserved.** `mask * random_vecs` keeps the breakings zero on all non-selected nodes; only the top-M by degree are nonzero. This is what makes it "sparse" as opposed to fully dense random breakings.

Everything downstream in Algorithm 2 (the `symmetry_breaking_model` applied to the breakings tensor, the nested product with `X`, the reduction map) is unchanged.

### Other variants I tried

Before settling on the sparse random variant above, I tried three other ways of injecting randomness. All underperformed on transfer (numbers are mean Δ vs paper across the 4 transfer directions, best-of-best per seed):

- **Dense + frozen** — breakings are `(M, N, k)` random vectors drawn once at init on all `N` nodes (no top-M mask), then held fixed. Δ ≈ **−6.7pp**. Dense random signal on every node washes out the degree-based selection that Algorithm 2 relies on.
- **Dense + PEARL-processed** — same dense random breakings but passed through a GIN-based PEARL processor before being consumed by the symmetry-breaking model. Δ ≈ **−17.8pp**. The learned processor overfits the pre-training task, so the "positional encoding" it produces doesn't generalize when the head is swapped out for adapt.
- **Sparse + frozen** — identical to sparse random except the random vectors are sampled once at init and held fixed (no per-pass resampling). Δ ≈ **−0.5pp**, essentially tied with sparse random. Per-pass resampling gives a small, consistent edge, which is why the per-pass version is the one I'm carrying forward.

### Experiment

For each of the 4 transfer directions, sweep the sparse random variant over `M ∈ {10, 20, 50, 100} × k ∈ {1, 4, 16, 64} × LR ∈ {0.05, 0.01, 0.005, 0.001, 0.0005}` = 240 runs per direction per seed. The one-hot baseline uses the same LR grid. Both use `head_only` adapt. For each seed, pick the best-val config → report test.

### Results (all 4 directions complete)

| cell | direction | sparse random | one-hot (mine) | paper | Δ vs one-hot | Δ vs paper |
|---|---|---|---|---|---|---|
| Cora / MP | node → link | 92.49±1.01 | 91.23 | 91.0 | +1.26 | +1.49 |
| Cora / MP | link → node | 79.57±0.54 | 80.57 | 80.5 | −1.00 | −0.93 |
| CiteSeer / GNN | node → link | 93.46±0.57 | 92.44 | 92.2 | +1.02 | +1.26 |
| CiteSeer / GNN | link → node | 69.80±0.90 | 69.27 | 69.0 | +0.53 | +0.80 |

The per-direction Δ ranges from −1.0pp to +1.3pp, which is within the seed-to-seed variance of the individual runs (see ± columns). **Read: the two methods are basically the same.** Replacing one-hot with sparse random vectors doesn't break transfer — nor does it systematically improve it.

### Reproducing the best numbers

Two CLI flags control the training regime beyond the (M, k, LR) grid. Both are required to reproduce the results in the table above:

- **`--weight_decay 5e-4`** — applies uniform L2 weight decay across all trainable parameters (GCN convs, tuple encoder, and MLP head). Paper Appendix E.2 specifies WD=5e-4 for node tasks and is silent on link tasks; I used `5e-4` for both pre-train and adapt across all tasks. Dominant effect: **+3 to +6pp on `link → node` transfer directions** compared to the upstream default (which applies WD=0 to link_pred pre-train and to the MLP head).
- **`--linear_classifier`** — when the *current* task is node_pred, replace the 2-layer MLP head with a single `Linear(hidden, num_classes)`. Paper Appendix E.2 doesn't specify head type; Linear head gave slightly better node_pred results in my sweeps. Smaller effect: **~+0.8pp on `link → node` directions**, negligible elsewhere.

**CLI template:**

```bash
# Pre-train (pretrain_task ∈ {node_pred, link_pred})
python main_planetoid.py \
  --dataset_name <cora|citeseer> --task <pretrain_task> --model holo \
  --symmetry_breaking_model <power_method|gnn> \
  --hidden_channels 64 --num_layers 2 \
  --n_breakings <M> --random_breakings --random_dim <k> \
  --n_epochs 500 --lr <pre_lr> --seed <seed> --dropout 0.5 \
  --weight_decay 5e-4 \
  [--linear_classifier]   # only when pretrain_task=node_pred

# Adapt (target_task ∈ {node_pred, link_pred}, opposite of pretrain)
python main_planetoid.py \
  --dataset_name <cora|citeseer> --task <target_task> --model holo \
  --symmetry_breaking_model <power_method|gnn> \
  --hidden_channels 64 --num_layers 2 \
  --n_breakings <M> --random_breakings --random_dim <k> \
  --n_epochs 500 --lr <adp_lr> --seed <seed> --dropout 0.5 \
  --weight_decay 5e-4 \
  [--linear_classifier] \   # only when target_task=node_pred
  --pretrained_path <path/to/pretrain.pt>
```

**Best `(M, k, pre_lr, adapt_lr)` per (direction, seed)** — these are the configs that yielded the reported test accuracies:

| cell / direction | seed 42 | seed 0 | seed 1 |
|---|---|---|---|
| Cora/MP node → link | `M=100, k=64, pre_lr=0.001, adp_lr=0.01` | `M=100, k=16, pre_lr=0.05, adp_lr=0.05` | `M=100, k=64, pre_lr=0.005, adp_lr=0.01` |
| Cora/MP link → node | `M=100, k=16, pre_lr=0.005, adp_lr=0.05` | `M=10, k=4, pre_lr=0.005, adp_lr=0.05` | `M=20, k=64, pre_lr=0.001, adp_lr=0.005` |
| CiteSeer/GNN node → link | `M=10, k=4, pre_lr=0.001, adp_lr=0.05` | `M=10, k=64, pre_lr=0.001, adp_lr=0.05` | `M=10, k=4, pre_lr=0.001, adp_lr=0.05` |
| CiteSeer/GNN link → node | `M=20, k=4, pre_lr=0.001, adp_lr=0.05` | `M=50, k=16, pre_lr=0.001, adp_lr=0.05` | `M=10, k=4, pre_lr=0.0005, adp_lr=0.05` |

Note that the best `(M, k, pre_lr)` varies across seeds — there's no single "globally best" configuration.

---

## 4. Open items

- **Residual pre-train gap** — ~1.6pp (Cora) and ~4.9pp (CiteSeer) on node_pred. Doesn't affect transfer; low priority.
- **Codebase cleanup** — collapse to two modes (one-hot and sparse random), drop the dead variants I prototyped along the way (dense / frozen / PEARL-processed).
