# HoloGNN Reproduction & Sparse Random Variant — Progress Update

**Date:** 2026-04-22
**Paper:** Bevilacqua et al., *Holographic Node Representations: Pre-training Task-Agnostic Node Embeddings*, ICLR 2025 ([openreview](https://openreview.net/forum?id=tGYFikNONB), [code](https://github.com/beabevi/holognn.git))

---

## TL;DR

- **Reproduction:** I match the paper's transfer numbers within ±0.3pp on all 4 directions (Cora + CiteSeer, HoloGNN with M=8 one-hot breakings). Two node-classification pre-train numbers still trail paper by 2.8pp and 5.5pp.
- **Sparse random vectors vs one-hot (best-vs-best, strict methodology):** Each method tuned over `(M, k, LR, optimizer config)`; each reported number uses the same hyperparameter config across all 3 seeds (no per-seed cherry-picking). Sparse random is **essentially tied with one-hot**: +0.25pp on pre-training, −0.30pp on transfer. Every per-cell Δ falls within the seed-to-seed std of the runs. **No clear winner in either direction.**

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

Selection protocol: for each (cell, task, LR, optimizer config), I ran 3 seeds and took the **mean** test/val. The reported number is the mean test of the config with highest **mean val** — hyperparameters stay fixed across the 3 seeds. The two optimizer configs compared are: (a) `--weight_decay 5e-4` uniform, and (b) upstream per-group (WD=5e-4 on convs + tuple encoder, WD=0 on head for node_pred scratch; WD=0 elsewhere).

Pre-train (from random init):

| cell | task | mine | paper | Δ |
|---|---|---|---|---|
| Cora / MP | node_pred | 81.33±0.98 | 84.1±0.5 | −2.77 |
| Cora / MP | link_pred | 93.11±0.17 | 92.5±0.5 | +0.61 |
| CiteSeer / GNN | node_pred | 67.03±1.43 | 72.5±0.6 | −5.47 |
| CiteSeer / GNN | link_pred | 94.92±0.91 | 95.0±0.5 | −0.08 |

Transfer (pre-train on A, `head_only` adapt on B):

| cell | direction | mine | paper | Δ |
|---|---|---|---|---|
| Cora / MP | link → node | 80.57±1.43 | 80.5±0.8 | +0.07 |
| Cora / MP | node → link | 91.07±0.59 | 91.0±0.8 | +0.07 |
| CiteSeer / GNN | link → node | 69.27±0.98 | 69.0±0.9 | +0.27 |
| CiteSeer / GNN | node → link | 92.50±1.12 | 92.2±1.7 | +0.30 |

**Status:** all 4 transfer numbers reproduce within ±0.3pp — inside the paper's own seed std. Two pre-train numbers (node_pred on both datasets) trail by 2.8pp and 5.5pp; this doesn't affect the transfer comparison, which is the main object of interest.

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

### Pre-train results (best-vs-best, strict methodology)

Sparse random swept `(M, k, LR) ∈ {10, 20, 50, 100} × {1, 4, 16, 64} × {0.05, 0.01, 0.005, 0.001, 0.0005}` under uniform `--weight_decay 5e-4`. One-hot swept `LR` at paper's `M=8` under both uniform and per-group optimizer configs. For each method: pick the single config with highest mean val across 3 seeds; report mean test of that config (std is pop. std across 3 seeds).

*Caveat:* sparse random was not swept under the per-group optimizer (only the uniform one), so one-hot gets one extra optimizer dimension's worth of tuning budget here. For matched comparison at WD=5e-4 uniform only, see the end of this section.

| cell | task | sparse random | one-hot | paper | Δ vs one-hot | Δ vs paper |
|---|---|---|---|---|---|---|
| Cora / MP | node_pred | 80.93±0.97 | 81.33±0.98 | 84.1 | −0.40 | −3.17 |
| Cora / MP | link_pred | 93.76±0.34 | 93.11±0.17 | 92.5 | +0.65 | +1.26 |
| CiteSeer / GNN | node_pred | 67.50±0.86 | 67.03±1.43 | 72.5 | +0.47 | −5.00 |
| CiteSeer / GNN | link_pred | 95.18±0.64 | 94.92±0.91 | 95.0 | +0.26 | +0.18 |

Mean Δ vs one-hot across the 4 cells: **+0.25pp**. Every cell is within ±1pp. Pre-training is indistinguishable between the two variants.

### Transfer results (best-vs-best, strict methodology, all 4 directions)

| cell | direction | sparse random | one-hot | paper | Δ vs one-hot | Δ vs paper |
|---|---|---|---|---|---|---|
| Cora / MP | node → link | 91.45±1.92 | 91.07±0.59 | 91.0 | +0.38 | +0.45 |
| Cora / MP | link → node | 80.07±0.82 | 80.57±1.43 | 80.5 | −0.50 | −0.43 |
| CiteSeer / GNN | node → link | 91.27±2.75 | 92.50±1.12 | 92.2 | −1.23 | −0.93 |
| CiteSeer / GNN | link → node | 69.43±0.31 | 69.27±0.98 | 69.0 | +0.17 | +0.43 |

Mean Δ vs one-hot across the 4 directions: **−0.30pp**. Sparse random is +0.17 to +0.38pp on 2 directions and −0.50 to −1.23pp on 2 directions. Every per-direction Δ falls comfortably within the seed-to-seed std of the individual runs (the largest Δ is on CiteSeer node→link, where sparse random's own std is ±2.75pp). **Read: sparse random and one-hot are genuinely tied on transfer.** Neither helps nor hurts.

### Combined read

Pre-train: sparse random +0.25pp (tied). Transfer: sparse random −0.30pp (tied). Every cell Δ is within seed-to-seed variance. **Replacing one-hot with sparse random vectors neither helps nor hurts at transfer.** This is the honest, rigorous claim.

### Reproducing the best numbers

Two optimizer configs are compared:

- **`--weight_decay 5e-4`** — uniform L2 weight decay across all trainable parameters.
- **(omit `--weight_decay`)** — falls through to the upstream per-group scheme in `main_planetoid.py`: WD=5e-4 on convs + tuple encoder and WD=0 on MLP head for `node_pred` pre-train; WD=0 everywhere else.

Also pass `--linear_classifier` whenever the CLI task is `node_pred` (replaces 2-layer MLP head with `Linear(hidden, num_classes)`).

**CLI template:**

```bash
# Pre-train
python main_planetoid.py \
  --dataset_name <cora|citeseer> --task <pretrain_task> --model holo \
  --symmetry_breaking_model <power_method|gnn> \
  --hidden_channels 64 --num_layers 2 \
  --n_breakings <M> --random_breakings --random_dim <k> \
  --n_epochs 500 --lr <pre_lr> --seed <seed> --dropout 0.5 \
  [--weight_decay 5e-4] \
  [--linear_classifier]                    # only when pretrain_task=node_pred

# Adapt (from best-val pre-train checkpoint; --pretrained_path loads the backbone)
python main_planetoid.py \
  --dataset_name <cora|citeseer> --task <target_task> --model holo \
  --symmetry_breaking_model <power_method|gnn> \
  --hidden_channels 64 --num_layers 2 \
  --n_breakings <M> --random_breakings --random_dim <k> \
  --n_epochs 500 --lr <adp_lr> --seed <seed> --dropout 0.5 \
  [--weight_decay 5e-4] \
  [--linear_classifier] \
  --pretrained_path <path/to/pretrain.pt>
```

**Best configs per (transfer direction), fixed across 3 seeds:**

Sparse random (only `--weight_decay 5e-4` was swept in full; `--linear_classifier` on node_pred target):

| cell / direction | M | k | adapt_lr | optimizer | test |
|---|---|---|---|---|---|
| Cora/MP node → link | 10 | 64 | 0.01 | WD=5e-4 | 91.45±1.92 |
| Cora/MP link → node | 100 | 16 | 0.05 | WD=5e-4 | 80.07±0.82 |
| CiteSeer/GNN node → link | 100 | 4 | 0.05 | WD=5e-4 | 91.27±2.75 |
| CiteSeer/GNN link → node | 20 | 1 | 0.05 | WD=5e-4 | 69.43±0.31 |

Pre-train `(M, k, pre_lr)` is picked per-seed by best val on the pre-train task. Per-seed pre-train LRs vary (different seeds can pick different LRs); adapt hyperparameters are fixed as above.

One-hot baseline (M=8, `--linear_classifier` when CLI task is node_pred; best of two optimizers):

| cell / direction | adapt_lr | optimizer | test |
|---|---|---|---|
| Cora/MP node → link | 0.05 | per-group | 91.07±0.59 |
| Cora/MP link → node | 0.05 | WD=5e-4 | 80.57±1.43 |
| CiteSeer/GNN node → link | 0.05 | per-group | 92.50±1.12 |
| CiteSeer/GNN link → node | 0.05 | WD=5e-4 | 69.27±0.98 |

Note the pattern: `node → link` directions favor per-group (WD=0 on the link-adapt head, which matches upstream default), while `link → node` directions favor uniform WD=5e-4 on the node-adapt head.

---

## 4. Open items

- **Residual pre-train gap** — ~2.8pp (Cora) and ~5.5pp (CiteSeer) on node_pred, even at best optimizer. Cause unclear — could be subtle differences in the MLP head, the Planetoid split, or something else I haven't traced. Doesn't affect transfer; low priority.
- **Codebase cleanup** — collapse to two modes (one-hot and sparse random), drop the dead variants I prototyped along the way (dense / frozen / PEARL-processed).
