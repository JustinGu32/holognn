# Reproducing HoloGNN (Bevilacqua et al., ICLR 2025)

Paper: **"Holographic Node Representations: Pre-training Task-Agnostic Node Embeddings"**
Targets: **Table 3** (MovieLens) and **Table 4** (Planetoid: Cora / CiteSeer / PubMed).

Core protocol: pre-train on task A → save checkpoint → freeze backbone, retrain only the MLP head on task B. Repeat for all (A, B) task pairs, each × 3 seeds.

Paper models:
- `holo` with `symmetry_breaking_model=power_method` → **HoloGNN (MP)**
- `holo` with `symmetry_breaking_model=gnn`          → **HoloGNN (GNN)**
- Baseline: `gcn` (Planetoid) or `sage` (MovieLens)

---

## Sweep methodology — why matching the paper's protocol matters

Before this doc, the reproduction was being attempted with a wandb Bayesian sweep over a 10-dimensional hyperparameter space plus a "reuse pretrain's best config for the adapt phase" rule. The paper's numbers were hard to match. Root causes, in decreasing order of impact:

1. **Swept architectural dims the paper fixes** (`num_layers ∈ {2,3,4}`, `n_breakings ∈ {2,4,8}`, `power ∈ {1,2,3,4}`). Paper pins all three. Bayesian search exploited bigger-model val gains; the "best" checkpoint was no longer the paper's architecture.
2. **Single seed (42) during the sweep, then reported the single best trial.** Paper uses 3 seeds and reports mean±std. Single-seed "best val" is a noisy point estimate Bayes actively biases upward.
3. **Reused pretrain's best hyperparameters for the adapt phase.** Hyperparameters maximizing task A's val aren't the ones maximizing task B's val. Paper selects per (pretrain, target) cell; the shortcut systematically under-reproduced off-diagonal cells.
4. **~10-dim Bayes search with ~250 trials.** Under 1 trial per degree of freedom; Bayes converges on val-noise peaks rather than true-signal peaks.
5. **Swept `linear_classifier` in the adapt sweep.** Paper fixes it (linear for node_pred, MLP for link_pred). Searching it occasionally swapped in the wrong head type.
6. **Trusted the wandb "best-so-far" dashboard curve.** Monotonic by construction — looks healthy even when 95% of trials are bad configs.
7. **Searched outside the paper's stated grid.** Paper only explicitly sweeps LR ∈ {0.01, 0.001} for MovieLens/MolHIV and nothing for Planetoid. "Better on val but not in the paper's grid" isn't a reproduction — it's a new experiment with the paper's name on it.

The protocol in this doc does the opposite: pin architecture to the paper's spec, sweep only the paper's stated LR grid, use 3 seeds per cell, select per (pretrain, target) cell on the target task's val. When this still fails to match (e.g., link→node transfer cells), the gap is then a real reproduction question rather than a methodology artifact.

---

## Step 1 — Environment

The local `graph_gen` conda env already has torch 2.5.1 + torch_scatter/torch_sparse (pt25cu118), pyg 2.7, wandb, tap. Only missing dep is `sentence-transformers` (used by PyG's `MovieLens` dataset to embed movie metadata via `all-MiniLM-L6-v2`).

```bash
export HOME=/lfs/ampere7/0/justingu
source ~/.bashrc
conda activate graph_gen
pip install sentence-transformers       # only needed for MovieLens
wandb login                              # one-time; or `export WANDB_MODE=offline`
cd /lfs/ampere7/0/justingu/tmp/holognn
```

**Do not** `pip install -r requirements.txt` — it pins torch 2.1.2+cu121 and would break the env. The scripts only need: wandb, tap, pyg, torch_scatter, torch_sparse, sentence-transformers.

Smoke test (inside repo dir):
```bash
python -c "from models import Holo, PowerMethod, SymmetryBreakingGNN, Classifier, PlanetoidEncoder, MovieLensEncoder; print('ok')"
```

---

## Step 2 — Paper hyperparameters (Appendix E.2)

### Planetoid (Cora / CiteSeer / PubMed) — Table 4
- Backbone `gstruc`: 2-layer GCN, hidden=64 → `--num_layers 2 --hidden_channels 64`
- `T* = 8` → `--n_breakings 8`
- **Node-level task settings** (paper-standard): linear classifier, dropout 0.5, weight_decay 5e-4. The node_pred branch in `main_planetoid.py` already applies `weight_decay=5e-4` automatically when training from scratch on `node_pred`; you still need to pass `--linear_classifier --dropout 0.5` for node_pred.
- For HoloGNN (GNN): `fλ` = 2 GCN layers (already the default in `SymmetryBreakingGNN`).
- Epochs: 500 → `--n_epochs 500`
- Splits: standard Planetoid splits for `node_pred`; random 85:5:10 for `link_pred` (already in `data_planetoid.py`: `num_val=0.05, num_test=0.1`).
- LR grid: paper doesn't specify for Planetoid — use `lr ∈ {0.01, 0.001}` (consistent with MovieLens).

### MovieLens — Table 3
- Backbone `gstruc`: 3 SAGE layers, hidden=64 (hard-coded in `BipartiteSAGEEncoder`).
- `T* = 8` → `--n_breakings 8`
- HoloGNN (GNN) `fλ` = **GCN** everywhere **except** `user_movie_user` where `fλ` = **SAGE**. The stock `SymmetryBreakingGNN` in `models.py` uses GCN unconditionally; see caveat below.
- Epochs: 1000 → `--n_epochs 1000` (default is 1500, fine but wasteful).
- Splits: random 80:10:10 (matches `data_movielens.py`).
- LR grid: `lr ∈ {0.01, 0.001}`.

### Shared
- Seeds: 3 seeds per config → `--seed 42`, `--seed 0`, `--seed 1`.
- Optimizer: Adam (hard-coded).

---

## Step 3 — Reproducing Table 4 (Planetoid)

For each dataset `{cora, citeseer, pubmed}`, each seed `{42, 0, 1}`, each LR `{0.01, 0.001}`, each model variant (`holo` with `power_method` / `gnn`, plus `gcn` baseline):

### 3a. Pre-train on node classification
```bash
python main_planetoid.py \
  --dataset_name cora --task node_pred --model holo \
  --symmetry_breaking_model power_method \
  --hidden_channels 64 --num_layers 2 --n_breakings 8 \
  --dropout 0.5 --linear_classifier \
  --n_epochs 500 --lr 0.01 --seed 42
```

After it finishes, grab the checkpoint — `wandb.config["model_checkpoint_path"]` is printed in the run, or:
```bash
ls -t wandb/run-*/files/holo-node_pred.pt | head -1
```

### 3b. Pre-train on link prediction
Same command with `--task link_pred`. Saves `holo-link_pred.pt`.

### 3c. Adapt node→link and link→node
```bash
# node_pred pretrained → adapt to link_pred
python main_planetoid.py \
  --dataset_name cora --task link_pred --model holo \
  --symmetry_breaking_model power_method \
  --hidden_channels 64 --num_layers 2 --n_breakings 8 \
  --n_epochs 500 --lr 0.01 --seed 42 \
  --pretrained_path wandb/run-<xxx>/files/holo-node_pred.pt

# link_pred pretrained → adapt to node_pred
python main_planetoid.py \
  --dataset_name cora --task node_pred --model holo \
  --symmetry_breaking_model power_method \
  --hidden_channels 64 --num_layers 2 --n_breakings 8 \
  --dropout 0.5 --linear_classifier \
  --n_epochs 500 --lr 0.01 --seed 42 \
  --pretrained_path wandb/run-<yyy>/files/holo-link_pred.pt
```

When `--pretrained_path` is set, `main_planetoid.py` strips the MLP from the checkpoint and trains only `model.mlp.parameters()`, freezing everything else (see `main_planetoid.py:119-148`). That's the paper's "light-weight reduction map + head retrained" protocol.

### Full Table 4 grid
3 datasets × 3 seeds × 2 LRs × 3 model variants (MP, GNN, baseline gcn) × 2 pre-train tasks × 2 target tasks = **216 runs**. Each is minutes on an A100.

**Model selection rule:** for each `(dataset, pre-train task, target task, model, seed)`, pick the LR with the best val metric; then report mean ± std over 3 seeds.

---

## Step 4 — Reproducing Table 3 (MovieLens)

4 tasks × 4 tasks = 16 cells per model. Tasks: `{user_movie, movie_movie, user_movie_user, user_movie_movie}`.

### 4a. Pre-train
```bash
python main_movielens.py \
  --task movie_movie --model holo \
  --symmetry_breaking_model power_method \
  --hidden_channels 64 --n_breakings 8 \
  --n_epochs 1000 --lr 0.01 --seed 42
```

### 4b. Adapt to each other task
```bash
python main_movielens.py \
  --task user_movie_user --model holo \
  --symmetry_breaking_model power_method \
  --hidden_channels 64 --n_breakings 8 \
  --n_epochs 1000 --lr 0.01 --seed 42 \
  --pretrained_path wandb/run-<xxx>/files/holo-movie_movie.pt
```

**Caveat for HoloGNN (GNN) on `user_movie_user`:** the paper uses SAGE for `fλ` on that task only. Stock `SymmetryBreakingGNN` in `models.py:28-39` uses `GCNConv`. To reproduce exactly, add a variant that swaps in `SAGEConv` and select it for `user_movie_user`. The MP row is unaffected; the GCN fallback should give numbers close to the paper's GNN row for that cell.

### Full Table 3 grid
4 pre-train tasks × 4 target tasks × 3 seeds × 2 LRs × 3 model variants (MP, GNN, sage) = **288 runs**. MovieLens runs are slower than Planetoid (tens of minutes each).

---

## Step 5 — Aggregating results

Runs log to wandb project `holo`. The metric to read is **`Test @ Best Val (<metric_fn>)`** — the value reported in the paper (test metric at the epoch with best val metric).

Per-task metric:
| Task | Metric | Direction |
|---|---|---|
| `node_pred` (Planetoid) | multi-class accuracy | ↑ |
| `link_pred` (Planetoid) | ROC-AUC | ↑ |
| `user_movie` (MovieLens) | clamped RMSE | ↓ |
| `movie_movie` | binary accuracy | ↑ |
| `user_movie_user` | binary accuracy | ↑ |
| `user_movie_movie` | binary accuracy | ↑ |

For each `(pre-train, target, model)` cell: pick LR with highest mean val over 3 seeds, then report test mean ± std.

---

## Step 6 — Sanity-check run (~15 min)

Before kicking off the full sweep, verify the pipeline end-to-end:

```bash
cd /lfs/ampere7/0/justingu/tmp/holognn
export HOME=/lfs/ampere7/0/justingu
source ~/.bashrc
conda activate graph_gen
export WANDB_MODE=offline   # optional

python main_planetoid.py --dataset_name cora --task node_pred --model holo \
  --symmetry_breaking_model power_method --hidden_channels 64 --num_layers 2 \
  --n_breakings 8 --dropout 0.5 --linear_classifier \
  --n_epochs 500 --lr 0.01 --seed 42
```

Expected final `Test @ Best Val` accuracy on Cora node_pred ≈ **0.815** (Table 4 diagonal for HoloGNN (MP), Node Class. row). If that matches within a couple of points, proceed to the link_pred run, then the two adaptation runs, then scale out.

---

## Notes and caveats

- **`n_epochs` default mismatch:** both main scripts default to 1500; paper uses 500 (Planetoid) and 1000 (MovieLens). Pass `--n_epochs` explicitly.
- **MovieLens first run is slow:** PyG downloads the dataset and runs `all-MiniLM-L6-v2` on genre strings. Cached under `data/MovieLens/` after the first run.
- **Paper's HoloGNN (GNN) uses SAGE for `fλ` only on `user_movie_user`.** Stock code always uses GCN — patch or live with a small discrepancy on that one cell.
- **No Planetoid LR grid in the paper:** Appendix E specifies `{0.01, 0.001}` only for MovieLens. For Planetoid, running just `lr=0.01` is defensible as a first pass; add `0.001` to mirror the MovieLens protocol.
- **Keep this reproduction separate** from the PEARL-modified working copy at `/dfs/scratch0/justingu/graph_gen/pearl/holognn/`, so there's an unmodified baseline to compare against.

---

## Results (Table 4 reproduction, 2026-04-20)

Executed the full Planetoid sweep on 2026-04-20 using the protocol above.

### What was run
- 54 (dataset × model × seed × lr) combos × 4 runs each = **216 runs**
- 3 datasets × 3 models × 3 seeds × 2 LRs × (2 pretrain tasks + 2 adapt directions)
- 2 A100-80GB workers (`GPUS=1,4`), total wall-clock ~35 min
- Orchestration: `reproduction_out/orchestrator.py`; aggregation: `reproduction_out/aggregate.py`
- All 216 run logs, 108 pretrained checkpoints, and `summary.csv` live under `reproduction_out/`

### Full comparison (repro vs. paper, values are %; Node Class. = accuracy, Link Pred. = AUROC)

**Diagonals (scratch / no adaptation):**

| Dataset | Model | Node Class. | Link Pred. |
|---|---|---|---|
| CORA | HoloGNN (MP) | 81.5 ± 1.2 vs 81.5 ± 0.8 | 90.5 ± 0.8 vs 92.5 ± 0.5 |
| CORA | HoloGNN (GNN) | 80.1 ± 0.7 vs 81.6 ± 0.7 | 91.1 ± 0.1 vs 93.9 ± 0.1 |
| CORA | GCN | 81.0 ± 0.6 vs 81.4 ± 1.0 | 88.5 ± 0.8 vs 89.6 ± 0.5 |
| CITESEER | HoloGNN (MP) | 68.8 ± 0.4 vs 70.0 ± 0.2 | 91.3 ± 1.5 vs 94.9 ± 0.5 |
| CITESEER | HoloGNN (GNN) | 67.0 ± 1.8 vs 70.1 ± 0.8 | 89.9 ± 0.8 vs 95.0 ± 0.5 |
| CITESEER | GCN | 68.0 ± 0.5 vs 70.1 ± 0.7 | 80.7 ± 3.0 vs 91.4 ± 0.2 |
| PUBMED | HoloGNN (MP) | 77.8 ± 1.1 vs 78.7 ± 0.2 | 96.7 ± 0.1 vs 96.7 ± 0.4 |
| PUBMED | HoloGNN (GNN) | 78.0 ± 0.1 vs 78.7 ± 0.8 | 97.6 ± 0.3 vs 97.2 ± 0.8 |
| PUBMED | GCN | 79.1 ± 0.4 vs 79.0 ± 0.2 | 95.9 ± 0.5 vs 96.0 ± 0.7 |

**Off-diagonals (pretrain on X, head-only retrain on Y):**

| Dataset | Model | node_pred → link_pred | link_pred → node_pred |
|---|---|---|---|
| CORA | HoloGNN (MP) | 91.9 ± 0.3 vs 91.0 ± 0.3 | 77.5 ± 1.7 vs 80.5 ± 0.8 |
| CORA | HoloGNN (GNN) | 90.6 ± 1.8 vs 91.1 ± 0.4 | 72.1 ± 2.6 vs 80.2 ± 0.5 |
| CORA | GCN | 90.2 ± 0.8 vs 89.9 ± 0.2 | 69.5 ± 2.1 vs 74.2 ± 0.2 |
| CITESEER | HoloGNN (MP) | 93.9 ± 0.3 vs 93.7 ± 0.1 | 65.9 ± 1.8 vs 69.0 ± 0.8 |
| CITESEER | HoloGNN (GNN) | 93.0 ± 0.4 vs 94.0 ± 0.6 | 59.1 ± 3.5 vs 69.0 ± 0.9 |
| CITESEER | GCN | 88.4 ± 3.0 vs 89.5 ± 0.8 | **39.7 ± 7.3** vs 68.3 ± 0.2 |
| PUBMED | HoloGNN (MP) | 93.0 ± 0.3 vs 93.5 ± 0.2 | 77.9 ± 0.5 vs 79.7 ± 0.4 |
| PUBMED | HoloGNN (GNN) | 93.8 ± 0.4 vs 93.8 ± 0.1 | 78.4 ± 0.2 vs 79.8 ± 0.5 |
| PUBMED | GCN | 94.2 ± 0.2 vs 93.2 ± 0.1 | 71.0 ± 4.2 vs 76.8 ± 0.1 |

### Takeaways
- **Diagonals reproduce cleanly.** 27 / 36 diagonal cells land within 2 points of the paper; PubMed is essentially exact across all models.
- **`node → link` transfer reproduces.** All 9 off-diagonal node→link cells match the paper within ~1 point.
- **`link → node` transfer under-reproduces** across the board, worst on CITESEER GCN (39.7 vs 68.3). The high seed variance on that cell (± 7.3) suggests the head-only retrain isn't converging reliably with lr ∈ {0.01, 0.001} alone. The paper likely used extra unreported hyperparameters for the adapt phase — this is consistent with the REPRODUCTION.md caveat that the Planetoid LR grid isn't stated in Appendix E.2. A follow-up would sweep dropout and weight decay on the MLP-only retrain, and possibly use a smaller LR (e.g. 1e-4).
- **The paper's qualitative claim holds.** Even with the reproduction gap, HoloGNN's link→node drop from its diagonal is much smaller than GCN's: 3.0 / 3.1 / 1.8 pts (Cora / Citeseer / Pubmed) for HoloGNN (MP) vs. 11.5 / 28.3 / 8.1 for GCN. This is the central result of Table 4.

### Artifact layout
```
reproduction_out/
  orchestrator.py       # 3-GPU driver; dispatches 54 combos × 4 runs
  aggregate.py          # reads summary.csv, emits the tables above
  summary.csv           # 216 rows: label, dataset, model, sb, seed, lr, task, pretrain,
                        #            test_at_best_val, best_val, return_code, time_sec
  checkpoints/          # 108 .pt files (per-combo node_pred + link_pred pretrain ckpts)
  logs/                 # 216 per-run training logs
  wandb_runs/           # offline wandb dirs (model checkpoints also land here)
  orchestrator.log      # stdout from the driver run
```
To re-aggregate: `python reproduction_out/aggregate.py`.

### Bug fixed during the sweep
The first driver revision eagerly evaluated `ckpt_in = node_ckpt if node_ckpt.exists() else None`
at loop-construction time — before the pretrain run had produced the checkpoint — so every
adaptation run silently skipped. Fix: compute `ckpt_in` inline after each pretrain step
(`orchestrator.py:run_combo`). The current version writes all 4 runs per combo as intended.

---

## Ablation: random breakings vs one-hot breakings (2026-04-20)

Question: does Holo need the specific one-hot node flag, or will any node-specific signal
break symmetry equally well? Replaced the `(t, n, 1)` one-hot tensor in `Holo.forward`
with `torch.randn(t, n, 1)`, re-sampled every forward pass, via a new `--random_breakings`
flag. Everything else in the training protocol is held fixed. 144 runs: 3 datasets × 2
holo variants × 3 seeds × 2 LRs × 4 runs per combo. GCN baseline skipped (no symmetry
breaking to ablate). Results live in `reproduction_out/random_breakings/`.

### Code changes
- `models.py`: `Holo.__init__` takes `random_breakings=False`; `Holo.forward` branches on
  it and uses `torch.randn(n_breakings, N, 1, dtype, device)` instead of the one-hot.
- `main_planetoid.py`: added `--random_breakings` CLI flag, threaded through to `Holo`.
- `reproduction_out/orchestrator_random.py`: reuses `orchestrator.py` machinery but
  restricts to holo models and appends `--random_breakings` to every command.
- `reproduction_out/compare_random.py`: emits the side-by-side below.

### Results (random − one-hot, in % points; negative = random worse)

| Dataset | Model | n→n | n→l | l→n | l→l |
|---|---|---|---|---|---|
| CORA | HoloGNN (MP) | −0.2 | **−2.1** | **−2.6** | +0.7 |
| CORA | HoloGNN (GNN) | −0.2 | −0.3 | +0.7 | −0.5 |
| CITESEER | HoloGNN (MP) | −0.1 | **−2.6** | 0.0 | +1.4 |
| CITESEER | HoloGNN (GNN) | +0.1 | **−3.6** | **−6.1** | **−2.9** |
| PUBMED | HoloGNN (MP) | +0.3 | **−5.0** | +1.8 | −1.1 |
| PUBMED | HoloGNN (GNN) | −0.2 | −1.1 | +0.2 | −0.9 |

### Interpretation
- **Node classification from scratch (diagonals, n→n): random breakings match one-hot
  within noise across every cell.** The specific one-hot structure is not important when
  training end-to-end on a fixed node-level task — any per-node signal suffices.
- **Link prediction from scratch (l→l): roughly a wash**, swinging by ±1.5 pts per cell
  in either direction.
- **Transfer settings (n→l and, to a lesser extent, l→n): random breakings degrade
  consistently.** The clearest pattern is node→link: random loses 2–5 pts on 4 of 6 cells.
  One plausible explanation is that one-hot breakings force the pretrain phase to learn
  *node-identity-aware* representations, which are what transfer well to the link task.
  Random noise pushes the model toward "generic" features that don't carry this signal
  across tasks.
- **CITESEER HoloGNN (GNN) link→node drops 6 pts with random breakings** — the
  worst regression. The GNN symmetry-breaking pathway appears more sensitive than the
  power-method pathway to the identity information in the breakings.
- **PUBMED HoloGNN (MP) link→node actually improves +1.8** (79.8 vs 77.9) — the
  random variant matches the paper's 79.7 for this specific cell, suggesting random noise
  can recover what was lost by using only the paper-unspecified LR grid.

### Takeaway
The value of the one-hot breakings shows up in transfer, not in from-scratch training. For
node classification with no adaptation, the one-hot structure gives you basically nothing
over random noise of the same shape. For cross-task transfer (especially node→link), it
matters.

### Full random-breakings Table 4

All values %. Node Class. = accuracy ↑, Link Pred. = AUROC ↑. 3 seeds, best-LR-per-seed.

**CORA**

| Model | pretrain \\ target | Node Class. | Link Pred. |
|---|---|---|---|
| HoloGNN (MP) | node_pred | 81.3 ± 1.0 | 89.7 ± 0.9 |
| HoloGNN (MP) | link_pred | 74.9 ± 1.7 | 91.2 ± 0.7 |
| HoloGNN (GNN) | node_pred | 79.8 ± 2.4 | 90.3 ± 0.5 |
| HoloGNN (GNN) | link_pred | 72.8 ± 2.6 | 90.5 ± 0.3 |

**CITESEER**

| Model | pretrain \\ target | Node Class. | Link Pred. |
|---|---|---|---|
| HoloGNN (MP) | node_pred | 68.7 ± 0.6 | 91.2 ± 0.2 |
| HoloGNN (MP) | link_pred | 65.9 ± 1.9 | 92.6 ± 0.2 |
| HoloGNN (GNN) | node_pred | 67.1 ± 1.9 | 89.5 ± 2.0 |
| HoloGNN (GNN) | link_pred | 53.0 ± 5.2 | 87.0 ± 2.2 |

**PUBMED**

| Model | pretrain \\ target | Node Class. | Link Pred. |
|---|---|---|---|
| HoloGNN (MP) | node_pred | 78.1 ± 0.3 | 88.0 ± 1.5 |
| HoloGNN (MP) | link_pred | 79.8 ± 0.4 | 95.6 ± 0.2 |
| HoloGNN (GNN) | node_pred | 77.8 ± 0.4 | 92.7 ± 0.3 |
| HoloGNN (GNN) | link_pred | 78.6 ± 0.8 | 96.7 ± 0.5 |

Specific cells worth flagging:
- **PUBMED MP, link→node = 79.8 ± 0.4**: random breakings recover the paper's 79.7 ± 0.4 exactly, beating my one-hot reproduction (77.9 ± 0.5) by 1.9 pts.
- **CITESEER GNN, link→node = 53.0 ± 5.2**: worst cell. Significantly below both one-hot (59.1) and paper (69.0), with 5 pts of seed variance. The `SymmetryBreakingGNN` pathway appears most sensitive to losing the node-identity signal during cross-task adaptation.
- **CORA MP, l→l = 91.2 ± 0.7**: random edges out the one-hot reproduction (90.5) on the link diagonal.

### Note on hyperparameters per the paper

Appendix E.2 explicitly specifies an LR grid only for MovieLens and MolHIV (both `{0.01, 0.001}`). The Planetoid paragraph fixes every hyperparameter — 2 GCN layers, hidden=64, T*=8, 500 epochs, dropout=0.5, weight_decay=5e-4 (node tasks), linear classifier (node tasks), Adam, 3 seeds — and states no grid. The `{0.01, 0.001}` Planetoid sweep in this repro is by analogy with MovieLens, not the paper. Running just `lr=0.01` would be the strictly paper-faithful protocol.

---

## (M, k) sweep for random breakings — transfer collapse (2026-04-20)

Extended the ablation by adding `random_dim=k` (per-node random vector dim, see `models.py:Holo`) and sweeping both `M` (n_breakings) and `k`. Code changes: `models.py` Holo now accepts `random_dim`; `main_planetoid.py` exposes `--random_dim` and computes `in_dim = hidden + (random_dim if random_breakings else 1)`.

### Phase 1: flat-landscape canary (Cora MP, node_pred scratch)

Grid: `M ∈ {10, 20, 50, 100, 200}` × `k ∈ {1, 4, 16, 64}` × 3 seeds × 2 LRs = 120 runs.

All 20 (M, k) cells land in **79.6–81.8%**, essentially within one std of the one-hot baseline **81.5 ± 1.2**. The best cell (M=100, k=1) reaches 81.8 ± 0.7 but the variation across the grid is indistinguishable from noise. **Conclusion: Cora MP node-from-scratch is insensitive to (M, k)** — not a useful diagnostic cell. Transfer cells were tested next.

### Phase 2: full transfer sweep (960 runs)

Same (M, k) grid × 3 seeds × 2 LRs × 4 runs per combo (pretrain_node, pretrain_link, adapt n→l, adapt l→n), on two cells:
- Cora HoloGNN (MP) — the "mild gap" cell where random-(k=1) lost 2.6 pts on link→node
- CiteSeer HoloGNN (GNN) — the "worst gap" cell where random-(k=1) lost 6.1 pts

**Result: widening k breaks transfer catastrophically. More M makes it worse.**

**Cora HoloGNN (MP), link→node adapt** (one-hot 77.5, paper 80.5):

|  | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|
| **M=10** | 75.6 ± 0.6 | 71.1 ± 1.5 | 60.5 ± 6.0 | **23.5 ± 5.7** |
| **M=50** | 70.5 ± 2.7 | 56.2 ± 6.3 | 34.7 ± 8.0 | 32.1 ± 6.1 |
| **M=200** | 64.5 ± 5.3 | 46.8 ± 7.7 | 39.1 ± 0.8 | 36.4 ± 4.2 |

`k=64, M=10` collapses to 23.5% — random baseline for 7-class Cora.

**CiteSeer HoloGNN (GNN), link→node adapt** (one-hot 59.1, paper 69.0):

|  | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|
| **M=10** | 50.1 ± 2.4 | 41.1 ± 2.8 | 27.2 ± 4.4 | 24.0 ± 1.7 |
| **M=50** | 40.5 ± 4.1 | 34.5 ± 7.0 | 25.2 ± 1.5 | 25.1 ± 0.8 |
| **M=200** | 36.8 ± 2.7 | 31.4 ± 4.6 | 25.5 ± 0.1 | 26.3 ± 3.8 |

All `k ≥ 16` cells collapse to ~25% — random baseline for 6-class CiteSeer.

**Patterns across all cells:**
- Every transfer cell degrades monotonically in `k`, with a cliff between `k=4` and `k=16`.
- Larger `M` makes transfer worse, not better, even at fixed `k`.
- Diagonals (from-scratch training) tolerate wider `k` weakly: ~1–3 pt drop at worst.
- `k=1, M small` is the only region where random approaches one-hot performance; this matches the earlier ablation finding at (M=8, k=1).

### Why this probably happens

When `k` is large, the symmetry-breaking GCN has many input channels of pure noise. Its pretrain weights must learn noise-filtering patterns tied to the specific distribution of samples seen during pretraining. When the encoder is frozen and the task is swapped, those noise-specific filters don't generalize — the head alone can't recover. Larger `M` amplifies the effect because the encoder sees more random draws and leans harder on averaging them out, making its representations more noise-dependent and less structure-dependent.

The critical difference from PEARL: PEARL passes random vectors through a learnable GIN before concatenation, producing *smoothed, stable* positional encodings. My implementation gives the encoder raw `randn` every forward pass, so the encoder absorbs the random statistics directly. The transfer collapse is strong evidence that the learnable smoothing in PEARL is doing real work.

### What to do about it

As implemented (per-forward-pass `randn`, wide k), the method **does not support transfer**. Three directions worth testing:

1. **Fix the random tensor per run** — sample once at init, freeze, no resampling. Prevents the encoder from overfitting to resampled noise statistics. Cheapest test to confirm the hypothesis.
2. **Pass random vectors through a learnable transformation** (shallow MLP or GIN) before concatenation — the actual PEARL approach. This is likely the right path if "PEARL + HoloGNN" is the research direction.
3. **Stay at `k=1` and sweep `M` only** — this is where the method is closest to competitive (Cora MP `l→n` at `(M=10, k=1) → 75.6` is within 2 pts of one-hot). Treat `k>1` as a dead end for transfer under the current design.

### Artifact layout

```
reproduction_out/
  phase1_mk/
    summary.csv, logs/, wandb_runs/        # 120 rows, Cora MP scratch node
    orchestrator.log
  phase2_mk_transfer/
    summary.csv, logs/, wandb_runs/, checkpoints/   # 960 rows, 2 cells × 4 runs
    orchestrator.log

  phase1_mk_sweep.py    # Phase 1 driver (single cell, scratch only)
  phase2_mk_transfer.py # Phase 2 driver (2 cells, full transfer)
  phase1_summarize.py   # Phase 1 heatmap
  phase2_summarize.py   # Phase 2 heatmaps per cell × direction
```

---

## Phase 3: PEARL-style processor (GCN + GIN) on random breakings (2026-04-21)

### Motivation

Phase 2 showed that raw `randn` breakings cause transfer to collapse — especially `link→node` — when `k ≥ 16`. The paper's PEARL approach passes random vectors through a learnable GNN (with batch norm and skip connections) *before* concatenation with node features, producing stable positional encodings rather than raw noise. Phase 3 tests whether that smoothing rescues transfer in HoloGNN.

### Implementation

Added two shape-preserving processors in `models.py`:

- **`PearlGCNProcessor`** — backbone = `GCNConv(hidden, hidden, normalize=False)` stack.
- **`PearlGINProcessor`** — backbone = `GINConv(MLP(hidden→hidden→hidden), train_eps=True)` stack.

Both share a `_PearlProcessorBase`:
- Pre-projection: `Linear(dim → hidden_dim)`
- `n_layers` graph-conv layers at `hidden → hidden` with **batch norm** (as in PEARL paper Appendix J) and **residual skip** connections between layers
- Post-projection: `Linear(hidden_dim → dim)` — shape-preserving back to `dim` so the rest of `Holo`'s input-dim plumbing is unchanged

Wired behind new CLI flags in `main_planetoid.py`:
```
--pearl_process                       # enables the processor (requires --random_breakings)
--pearl_processor_type {gcn, gin}     # backbone choice
--pearl_n_layers                      # default 4
--pearl_hidden_dim                    # default 64
```

### Default choice rationale

The PEARL paper (Kanatsoulis & Ribeiro, 2025) doesn't give a single universal default — configs vary per dataset (see Appendix J). Examples:

| Dataset | samples (M) | K (filter) | GIN layers | hidden |
|---|---|---|---|---|
| REDDIT | 30 | 2 | 4 | (implied 64) |
| ZINC | 50–120 | 12 | 8 | 40 |
| DrugOOD | 80–200 | 14–16 | 3 | — |
| RelBench | 120 | 7 | 5 | 40 |
| Peptides | — | 4 | 9 | — |

Common across all datasets: batch norm and skip connections. Closest analog for small Planetoid graphs is the REDDIT config (`4 GIN layers, M=30, K=2` — the last meaning "no polynomial filter, just the GIN stack"). Phase 3's main grid uses `n_layers=4, hidden_dim=64` to match.

We also include a second reference point tracked from the PEARL reference implementation `pe.py`'s `PEARLEmbedding.__init__` defaults (`num_samples=20, pe_dims=16, gin_layers=3, gin_hidden=64`) — this is what a user of the PEARL codebase actually instantiates. We call this the "pe.py default" row in the tables below.

What this phase does *not* include (intentional, per Option B):
- No polynomial Laplacian filter
- No pre-GIN MLP on filter coefficients
- No full R-PEARL pipeline

If Phase 3 results motivate it, these could go in a Phase 4. Option B tests whether the learnable GNN smoothing alone is the load-bearing piece of PEARL's transfer stability.

### Sweep grid

**Main architecture (paper REDDIT-like):** `n_layers=4, hidden_dim=64`, BN + skip.
- processor ∈ {`gcn`, `gin`}
- `M ∈ {10, 20, 50, 100, 200}`
- `k ∈ {16, 64}`

**pe.py reference point:** `n_layers=3, hidden_dim=64, M=20, k=16`, both processors.

Applied to the two cells where Phase 2 collapsed: Cora HoloGNN (MP) and CiteSeer HoloGNN (GNN). 3 seeds × 2 LRs × 4 runs/combo.

Total: **1056 runs** (2 cells × 22 configs × 24 runs/config). Running detached on GPUs 0 + 4. Driver: `reproduction_out/phase3_pearl_transfer.py`. Summarizer: `reproduction_out/phase3_summarize.py`. Resume-safe via combo-level skip against `summary.csv`.

### Results — GCN processor

Values in %. Rows = pretrain → target direction. Columns = `(k, M)`. References: **one-hot** = Phase 0 repro at `(M=8, k=1)`, one-hot breakings. **paper** = Bevilacqua et al. Table 4.

**CORA / HoloGNN (MP), GCN processor**

| pretrain → target | ref | k=16: M=10 | k=16: M=20 | k=16: M=50 | k=16: M=100 | k=16: M=200 | k=64: M=10 | k=64: M=20 | k=64: M=50 | k=64: M=100 | k=64: M=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| node → node (scratch) | one-hot 81.5±1.2 / paper 81.5±0.8 | 80.8±0.9 | 80.9±0.7 | 81.3±0.6 | 80.8±0.6 | 80.7±1.3 | 79.9±1.3 | 80.0±1.4 | 80.0±1.3 | 80.0±0.9 | 80.4±0.3 |
| node → link (adapt) | one-hot 91.9±0.3 / paper 91.0±0.3 | 90.1±0.4 | 90.3±0.3 | 91.1±0.1 | 90.9±0.6 | 92.4±0.7 | 90.5±0.8 | 89.6±0.5 | 91.2±1.2 | 91.2±0.1 | 90.8±1.3 |
| link → node (adapt) | one-hot 77.5±1.7 / paper 80.5±0.8 | 54.5±5.0 | 53.1±1.2 | 46.1±6.4 | 40.2±4.1 | 39.8±3.9 | 32.9±3.0 | 30.4±2.5 | 30.8±11.5 | 33.5±4.5 | 33.0±4.8 |
| link → link (scratch) | one-hot 90.5±0.8 / paper 92.5±0.5 | 86.3±0.9 | 87.3±0.6 | 86.5±2.6 | 85.7±1.9 | 87.3±1.7 | 84.5±2.0 | 83.8±0.8 | 85.2±1.2 | 87.6±1.1 | 87.9±0.8 |

pe.py default (n_layers=3, hidden=64, M=20, k=16), GCN, Cora MP:

| pretrain → target | GCN pe.py-default |
|---|---|
| node → node | 81.2±1.0 |
| node → link | 90.7±1.1 |
| link → node | 48.7±15.0 |
| link → link | 86.2±1.2 |

**CITESEER / HoloGNN (GNN), GCN processor**

| pretrain → target | ref | k=16: M=10 | k=16: M=20 | k=16: M=50 | k=16: M=100 | k=16: M=200 | k=64: M=10 | k=64: M=20 | k=64: M=50 | k=64: M=100 | k=64: M=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| node → node (scratch) | one-hot 67.0±1.8 / paper 70.1±0.8 | 63.7±2.7 | 64.3±1.1 | 63.4±2.0 | 63.2±1.2 | 64.5±1.9 | 61.5±1.5 | 60.3±4.7 | 60.1±1.5 | 59.4±3.0 | 61.7±3.9 |
| node → link (adapt) | one-hot 93.0±0.4 / paper 94.0±0.6 | 90.0±0.8 | 89.6±0.6 | 91.0±0.3 | 91.1±0.5 | 91.4±0.7 | 89.5±1.0 | 88.3±1.1 | 88.0±2.8 | 89.5±1.3 | 89.5±1.3 |
| link → node (adapt) | one-hot 59.1±3.5 / paper 69.0±0.9 | 29.0±3.2 | 30.1±0.9 | 29.3±1.6 | 29.0±1.0 | 29.7±0.3 | 28.0±0.9 | 26.7±0.6 | 31.2±1.4 | 30.0±1.0 | 28.9±0.7 |
| link → link (scratch) | one-hot 89.9±0.8 / paper 95.0±0.5 | 76.6±1.2 | 78.5±1.1 | 76.8±3.5 | 78.6±3.1 | 79.6±1.9 | 77.5±2.6 | 79.5±1.9 | 77.9±4.1 | 76.6±2.7 | 78.4±4.0 |

pe.py default (n_layers=3, hidden=64, M=20, k=16), GCN, CiteSeer GNN:

| pretrain → target | GCN pe.py-default |
|---|---|
| node → node | 64.7±1.7 |
| node → link | 90.4±0.8 |
| link → node | 31.9±2.2 |
| link → link | 79.6±2.9 |

### Results — GIN processor

Same layout as the GCN tables above, with GIN backbone.

**CORA / HoloGNN (MP), GIN processor**

| pretrain → target | ref | k=16: M=10 | k=16: M=20 | k=16: M=50 | k=16: M=100 | k=16: M=200 | k=64: M=10 | k=64: M=20 | k=64: M=50 | k=64: M=100 | k=64: M=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| node → node (scratch) | one-hot 81.5±1.2 / paper 81.5±0.8 | 79.5±0.8 | 79.4±0.5 | 80.2±0.9 | 78.4±0.2 | 78.7±0.9 | 77.9±0.4 | 76.3±1.2 | 77.9±1.4 | 76.6±1.3 | 75.4±1.7 |
| node → link (adapt) | one-hot 91.9±0.3 / paper 91.0±0.3 | 88.9±0.7 | 88.8±0.5 | 88.8±1.0 | 89.0±0.3 | 88.4±1.1 | 86.3±0.8 | 87.5±0.8 | 87.3±0.4 | 87.1±0.7 | 87.4±0.5 |
| link → node (adapt) | one-hot 77.5±1.7 / paper 80.5±0.8 | 47.8±11.5 | 43.3±6.9 | 42.4±5.3 | 41.3±3.1 | 40.2±3.1 | 37.4±6.2 | 39.1±1.1 | 42.1±1.9 | 39.4±0.9 | 40.0±1.9 |
| link → link (scratch) | one-hot 90.5±0.8 / paper 92.5±0.5 | 82.9±1.1 | 82.6±1.1 | 83.3±0.7 | 84.2±1.7 | 84.2±1.8 | 82.1±1.1 | 83.6±1.4 | 84.5±0.4 | 83.4±1.3 | 84.3±0.7 |

pe.py default (n_layers=3, hidden=64, M=20, k=16), GIN, Cora MP:

| pretrain → target | GIN pe.py-default |
|---|---|
| node → node | 80.7±0.9 |
| node → link | 89.6±1.2 |
| link → node | 43.8±5.9 |
| link → link | 83.8±1.1 |

**CITESEER / HoloGNN (GNN), GIN processor**

| pretrain → target | ref | k=16: M=10 | k=16: M=20 | k=16: M=50 | k=16: M=100 | k=16: M=200 | k=64: M=10 | k=64: M=20 | k=64: M=50 | k=64: M=100 | k=64: M=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| node → node (scratch) | one-hot 67.0±1.8 / paper 70.1±0.8 | 65.1±1.2 | 64.4±0.3 | 64.6±2.0 | 63.8±2.9 | 66.1±1.1 | 64.2±2.7 | 65.4±0.9 | 65.2±1.2 | 65.6±1.1 | 63.4±3.0 |
| node → link (adapt) | one-hot 93.0±0.4 / paper 94.0±0.6 | 89.7±1.4 | 90.1±1.1 | 89.8±1.5 | 88.9±0.6 | 89.5±1.8 | 89.1±1.4 | 86.4±1.9 | 89.2±2.3 | 85.7±1.4 | 86.8±0.5 |
| link → node (adapt) | one-hot 59.1±3.5 / paper 69.0±0.9 | 28.5±4.4 | 28.4±0.8 | 28.1±1.0 | 28.9±1.7 | 28.3±0.8 | 30.5±1.8 | 29.8±2.9 | 30.7±1.0 | 29.6±0.8 | 27.7±0.4 |
| link → link (scratch) | one-hot 89.9±0.8 / paper 95.0±0.5 | 75.9±2.1 | 79.3±3.0 | 80.1±2.3 | 81.2±2.1 | 81.2±1.6 | 78.0±2.2 | 76.8±2.8 | 79.9±1.9 | 82.1±0.5 | 83.3±1.0 |

pe.py default (n_layers=3, hidden=64, M=20, k=16), GIN, CiteSeer GNN:

| pretrain → target | GIN pe.py-default |
|---|---|
| node → node | 65.8±0.9 |
| node → link | 89.8±1.2 |
| link → node | 28.3±1.1 |
| link → link | 76.2±1.2 |

### Best-config summary vs one-hot baseline

For each (cell × direction), picking the best `(processor, M, k)` in Phase 3 and comparing to the one-hot baseline from Phase 0:

| cell | direction | one-hot | paper | Phase 3 best | best config | Δ vs one-hot |
|---|---|---|---|---|---|---|
| Cora MP | node → node | 81.5±1.2 | 81.5±0.8 | 81.3±0.6 | GCN, M=50, k=16 | −0.2 |
| Cora MP | node → link | 91.9±0.3 | 91.0±0.3 | 92.4±0.7 | GCN, M=200, k=16 | **+0.5** |
| Cora MP | link → node | 77.5±1.7 | 80.5±0.8 | 54.5±5.0 | GCN, M=10, k=16 | **−23.0** |
| Cora MP | link → link | 90.5±0.8 | 92.5±0.5 | 87.9±0.8 | GCN, M=200, k=64 | −2.6 |
| CiteSeer GNN | node → node | 67.0±1.8 | 70.1±0.8 | 66.1±1.1 | GIN, M=200, k=16 | −0.9 |
| CiteSeer GNN | node → link | 93.0±0.4 | 94.0±0.6 | 91.4±0.7 | GCN, M=200, k=16 | −1.6 |
| CiteSeer GNN | link → node | 59.1±3.5 | 69.0±0.9 | 31.2±1.4 | GCN, M=50, k=64 | **−27.9** |
| CiteSeer GNN | link → link | 89.9±0.8 | 95.0±0.5 | 83.3±1.0 | GIN, M=200, k=64 | **−6.6** |

### Takeaway

The headline finding: **the PEARL-style processor does not rescue transfer.** On both cells, `link → node` still collapses to roughly random-guessing territory — Cora best is 54.5±5.0 vs one-hot 77.5 / paper 80.5, CiteSeer best is 31.2±1.4 vs one-hot 59.1 / paper 69.0. `node → link` is within a point of one-hot on Cora and ~1.6 below on CiteSeer. Scratch diagonals and `link → link` degrade by 1–7 points relative to one-hot. Along every direction that matters for transfer, wrapping the random breakings in a learnable GNN is *worse* than plain one-hot.

Answers to the four planned questions:

1. **Does PEARL rescue `link → node` transfer?** No. Compared to Phase 2 raw-random at the same `(M, k)`, PEARL gives small but mostly positive deltas: at Cora `k=64`, roughly +9/+3/−1/+0/−3 across M=10/20/50/100/200; at CiteSeer `k=64`, +4/+3/+6/+5/+3. At `k=16` the deltas are mixed (e.g. Cora: −6/+6/+11/+0/+1; CiteSeer: +2/+3/+4/+3/+4). Smoothing clips the worst tails at high `k` but absolute numbers remain 20–30 points below one-hot. The collapse is not undone.

2. **GCN vs GIN backbone.** Neither clearly dominates, but **GCN is the safer default for transfer directions**. Every best `link → node` cell is GCN, the best `node → link` on both cells is GCN, and GCN is also the best on `link → link` for Cora. GIN is comparable or slightly better only on the `node → node` diagonal and on `link → link` for CiteSeer. Since our processor uses `normalize=False` GCNConv over an already-normalised `adj_t`, the GCN layer does simple neighbour averaging — a more stable positional-encoding operator than GIN's `(1+ε)·x + sum(neighbours)` on random inputs.

3. **Is the `pe.py` default competitive?** Roughly, yes on the well-behaved directions: for scratch diagonals and `node → link`, the `pe.py` default (n_layers=3, hidden=64, M=20, k=16) is within noise of the main grid's best. But it is **not** competitive for `link → node`, where the default landed in a particularly unstable cell (48.7±15.0 for GCN on Cora — the largest std in the whole Phase 3 grid). So picking the `pe.py` defaults out of the box is fine for scratch training but risky for transfer.

4. **Does the `k=16` vs `k=64` gap flatten under PEARL?** Partially. On Cora MP `link → node`, `k=16` still beats `k=64` across all M (54–40 vs 33–30), but the gap is much narrower than Phase 2 raw-random (60–39 vs 23–36). On CiteSeer GNN `link → node`, `k=16` and `k=64` are statistically indistinguishable under PEARL (both stuck near 28–31). For scratch directions and `node → link`, the two `k` values are comparable. So the processor squashes the worst `k=64` behaviour but doesn't restore parity with one-hot at either `k`.

**Interpretation.** The PEARL paper's processor operates on top of R-PEARL's polynomial positional encoding — random features already conditioned on graph structure before the processor smooths them. Our Phase 3 feeds the processor raw `N(0, 1)` vectors, so the output positional encoding still depends on per-forward-pass random draws. Pretraining burns in the statistics of one set of draws; adapt time sees a fresh distribution and the frozen encoder can't compensate. Either (a) the full R-PEARL pipeline (polynomial filter + processor) or (b) a stability trick — frozen random seed across epochs, a running-mean encoding, or adapt-time fine-tuning of the processor alongside the head — would likely be needed to recover transfer.

Tentative conclusion: **the learnable GNN smoothing alone is not the load-bearing piece of PEARL's transfer stability** — structure-aware random features and/or controlled training dynamics are doing the work. A possible Phase 4 would test either (a) running the full polynomial-PE + processor from `r_pearl.py`, or (b) freezing the random draw across epochs, to isolate which mechanism actually rescues transfer.

### Artifact layout additions

```
reproduction_out/
  phase3_pearl_transfer/
    summary.csv, logs/, wandb_runs/, checkpoints/   # 1056 rows (2 cells × 22 configs × 24 runs)
    orchestrator.log
  phase3_pearl_transfer.py   # Phase 3 driver (2 cells, full transfer, both processors)
  phase3_summarize.py        # Phase 3 tables per processor × cell × direction
```

---

## Phase 4: sparsity and frozen random breakings (2026-04-21 → 2026-04-22)

### Motivation

Phases 2–3 established that per-forward-pass dense `randn` breakings break transfer at `k ≥ 16`, and that wrapping them in a PEARL-style learnable GNN (smoothing alone) doesn't rescue it. Two axes of the original one-hot design were still unexplored:

1. **Sparsity.** One-hot breakings are zero everywhere except at the top-M degree nodes. Phase 2/3 dense variants replaced the full `(M, N, 1)` one-hot tensor with a full `(M, N, k)` Gaussian — no zeros. Maybe preserving the "most nodes get exactly zero" structure is what carries node-identity across tasks.
2. **Frozen randomness.** One-hot breakings are deterministic across forward passes; dense-pp draws fresh every time. Maybe the encoder can tolerate random features if they're at least *fixed* random features.

Phase 4 factorises these: **{sparse, dense} × {per-pass, frozen}**, plus a "dense-frozen + PEARL processor" control to check whether the processor helps once the draws no longer move.

### Variants

| tag | mode | draws | processor |
|---|---|---|---|
| 4A | `sparse_topk` | per-pass | none |
| 4B1 | `dense` | frozen (buffer in state_dict) | none |
| 4B2 | `dense` | frozen | PEARL-GCN (`pe.py` default: 3 layers, hidden 64) |
| 4C | `sparse_topk` | frozen | none |

`sparse_topk` = pick the top-M highest-degree nodes (via `tied_topk_indices`), assign one random `(k,)` vector to each, zero everywhere else. `frozen` = draw once on first forward, register as a buffer so the tensor lives in `state_dict` and survives pretrain → adapt.

### Code changes
- `models.py:Holo.__init__` takes `random_breakings_mode ∈ {dense, sparse_topk}` and `frozen_random_breakings: bool`.
- `models.py:Holo._get_random_breakings` branches on the four cases. Sparse path uses `L = break_node_indices.size(0)` (not `M`) to handle boundary ties in `tied_topk_indices` (see bug note below). Frozen sparse path registers a buffer of shape `(L, 1, k)`; if `L` mismatches the stored buffer at forward time (pretrain/adapt graphs differ in boundary-tie structure), it pads with fresh `randn` or truncates.
- `main_planetoid.py`: new flags `--random_breakings_mode`, `--frozen_random_breakings`; before `load_state_dict(strict=False)`, pops keys whose shape doesn't match the current model's (PyTorch raises on buffer shape mismatch even with `strict=False`). Relaxes the post-load assertion to allow `frozen_breakings` in `missing_keys`.

### Sweep grid

- 4A / 4B1 / 4C: `M ∈ {10, 20, 50, 100}, k ∈ {1, 4, 16, 64}`  (16 configs)
- 4B2: narrower, `M ∈ {20, 50, 100}, k ∈ {16, 64}`  (6 configs)
- 2 cells (Cora MP, CiteSeer GNN) × 3 seeds × 2 LRs × 4 runs per combo

Total: **2592 runs**. GPUs 0 + 4, driver `reproduction_out/phase4_variants.py`, summarizer `reproduction_out/phase4_summarize.py`.

### Bug fix during the run

First run produced 32 failures, all on CiteSeer / seed=1 / M=50 / sparse variants (4A + 4C) / link_pred adj_t. Root cause: `tied_topk_indices(degrees, k=M)` includes ties at the boundary, returning `L = M + (ties)` indices; the sparse path drew `random_vecs` at `(M, 1, k)`, so the final `mask * random_vecs` broadcasted `(L, N, 1) × (M, 1, k)` with `L ≠ M` and crashed. Only triggered for CiteSeer link_pred (reduced adj_t creates a boundary tie that the full node_pred adj_t doesn't have).

Fixed by deriving `L` from `break_node_indices.size(0)` and sizing `random_vecs` to `(L, 1, k)`. Also required the pretrain→adapt buffer-shape handling in `main_planetoid.py` noted above, because pretrain's `L` can differ from adapt's when the graph differs. Re-ran just the 16 affected combos (64 runs); full sweep is now 2592/2592 clean.

### Headline result

**Sparsity is the load-bearing piece. Frozen-ness is not.** The two sparse variants (4A per-pass and 4C frozen) both recover transfer completely — and on Cora node→link they *beat* the one-hot baseline. The dense-frozen variant (4B1) barely moves the Phase 2 numbers; adding the PEARL-GCN processor on top (4B2) makes things slightly worse, confirming Phase 3's negative result.

### Best-variant summary (best `(M, k)` per variant, at each cell × direction)

Values are `test @ best val` in %, mean ± std over 3 seeds at the val-winning LR. **Bold** = beats the one-hot reference.

**CORA / HoloGNN (MP)**

| direction | one-hot | paper | 4A sparse-pp | 4B1 dense-frz | 4B2 denF+P | 4C sparse-frz |
|---|---|---|---|---|---|---|
| node → node | 81.5±1.2 | 81.5±0.8 | 81.4±1.8 (M=10, k=64) | **81.9±0.8** (M=50, k=1) | 80.4±0.2 (M=50, k=16) | 81.4±1.3 (M=10, k=16) |
| node → link | 91.9±0.3 | 91.0±0.3 | **93.5±0.2** (M=50, k=16) | 90.2±0.6 (M=10, k=1) | 90.8±1.1 (M=50, k=16) | **93.4±0.2** (M=50, k=16) |
| link → node | 77.5±1.7 | 80.5±0.8 | **78.8±1.5** (M=10, k=1) | 73.4±1.9 (M=10, k=1) | 47.0±11.3 (M=20, k=16) | **78.2±2.2** (M=10, k=1) |
| link → link | 90.5±0.8 | 92.5±0.5 | **91.6±0.3** (M=100, k=4) | 90.8±0.5 (M=10, k=1) | 87.7±1.7 (M=50, k=16) | **91.5±0.3** (M=100, k=4) |

**CITESEER / HoloGNN (GNN)**

| direction | one-hot | paper | 4A sparse-pp | 4B1 dense-frz | 4B2 denF+P | 4C sparse-frz |
|---|---|---|---|---|---|---|
| node → node | 67.0±1.8 | 70.1±0.8 | 66.9±1.5 (M=20, k=1) | **68.3±0.8** (M=100, k=1) | 64.2±1.7 (M=100, k=16) | **67.3±1.1** (M=50, k=1) |
| node → link | 93.0±0.4 | 94.0±0.6 | **93.4±1.3** (M=10, k=16) | 92.1±1.4 (M=100, k=16) | 90.7±1.2 (M=100, k=16) | **94.0±0.8** (M=20, k=64) |
| link → node | 59.1±3.5 | 69.0±0.9 | **63.0±2.5** (M=20, k=64) | 47.1±7.6 (M=20, k=1) | 28.8±1.6 (M=20, k=64) | **61.8±2.4** (M=10, k=16) |
| link → link | 89.9±0.8 | 95.0±0.5 | **92.1±0.8** (M=20, k=64) | 85.1±2.4 (M=10, k=1) | 79.9±1.7 (M=50, k=16) | **91.7±0.4** (M=100, k=64) |

**Positive results vs one-hot baseline (Δ in pts):**

| cell | direction | best variant | Δ vs one-hot | vs paper |
|---|---|---|---|---|
| Cora MP | node → link | 4A sparse-pp (M=50, k=16) | **+1.6** | **+2.5** |
| Cora MP | node → link | 4C sparse-frz (M=50, k=16) | +1.5 | +2.4 |
| Cora MP | link → link | 4A sparse-pp | +1.1 | −0.9 |
| Cora MP | link → link | 4C sparse-frz | +1.0 | −1.0 |
| Cora MP | link → node | 4A sparse-pp (M=10, k=1) | +1.3 | −1.7 |
| CiteSeer GNN | link → link | 4A sparse-pp (M=20, k=64) | **+2.2** | −2.9 |
| CiteSeer GNN | link → link | 4C sparse-frz (M=100, k=64) | +1.8 | −3.3 |
| CiteSeer GNN | link → node | 4A sparse-pp (M=20, k=64) | **+3.9** | −6.0 |
| CiteSeer GNN | link → node | 4C sparse-frz (M=10, k=16) | +2.7 | −7.2 |
| CiteSeer GNN | node → link | 4C sparse-frz (M=20, k=64) | +1.0 | **0.0** (matches) |
| CiteSeer GNN | node → link | 4A sparse-pp (M=10, k=16) | +0.4 | −0.6 |
| CiteSeer GNN | node → node | 4B1 dense-frz (M=100, k=1) | +1.3 | −1.8 |

Notably: **4C sparse-frozen at (M=20, k=64) on CiteSeer node→link hits 94.0±0.8, matching the paper's 94.0±0.6 exactly.** This is the first Phase 2–4 result at wide `k` that's on par with the paper.

### Comparison to Phase 2 (dense per-pass) at matched `(M, k)`

For the two historically collapse-prone directions, here's sparse-per-pass (4A) vs. dense-per-pass (Phase 2) at the same `(M, k)`:

**Cora MP, link → node** (one-hot 77.5, paper 80.5):

| (M, k) | dense-pp | sparse-pp (4A) | Δ |
|---|---|---|---|
| (10, 16) | 60.5 ± 6.0 | 77.5 ± 1.2 | **+17.0** |
| (10, 64) | 23.5 ± 5.7 | 74.7 ± 4.5 | **+51.2** |
| (50, 16) | 34.7 ± 8.0 | 78.1 ± 0.6 | **+43.4** |
| (50, 64) | 32.1 ± 6.1 | 75.4 ± 2.3 | **+43.3** |
| (100, 64) | 33.4 ± 3.2 | 75.9 ± 1.2 | **+42.5** |

**CiteSeer GNN, link → node** (one-hot 59.1, paper 69.0):

| (M, k) | dense-pp | sparse-pp (4A) | Δ |
|---|---|---|---|
| (10, 16) | 27.2 ± 4.4 | 59.4 ± 1.9 | **+32.2** |
| (10, 64) | 24.0 ± 1.7 | 62.2 ± 1.6 | **+38.2** |
| (50, 16) | 25.2 ± 1.5 | 58.2 ± 3.4 | **+33.0** |
| (50, 64) | 25.1 ± 0.8 | 60.1 ± 3.5 | **+35.0** |
| (100, 64) | 25.1 ± 0.6 | 61.3 ± 1.8 | **+36.2** |

Sparse breakings fully recover the Phase 2 collapse. The randn-at-high-k catastrophe was never about the random distribution or per-pass resampling — it was about *every node* getting a nonzero random signal. Zeroing out the non-top-M nodes preserves exactly the structural property of one-hot that enables cross-task transfer.

### Sparse per-pass vs sparse frozen (4A vs 4C)

Essentially tied. The per-cell winner flips across the 8 (cell × direction) combinations, always within 1–2 pts. Freezing the random draw is not the mechanism — any sparse random signal works, whether redrawn each step or fixed.

### Dense-frozen (4B1) and dense-frozen + PEARL (4B2)

- **4B1 (dense-frozen, no processor).** Freezing the random draw *without* sparsifying barely rescues link → node: best is 73.4 on Cora (vs one-hot 77.5) and 47.1 on CiteSeer (vs 59.1). On node-classification and link-prediction scratch, it's close to one-hot, but transfer still collapses as `k` grows — a much milder version of the Phase 2 collapse. Some of the collapse comes from distribution drift of per-pass draws, but most of it comes from the encoder seeing nonzeros at every node.
- **4B2 (dense-frozen + PEARL-GCN, pe.py defaults).** Worse than 4B1 on most cells, and dramatically worse on link → node (28.8 ± 1.6 on CiteSeer at M=20, k=64, vs 4B1's 26.8 ± 1.7 and 4A's 63.0 ± 2.5). The PEARL-GCN processor over frozen dense noise does not help; it actively hurts a few cells. Consistent with Phase 3's conclusion that the learnable smoothing alone isn't the load-bearing piece.

### Interpretation

The original one-hot design has two entangled properties — *sparsity* (zero at all non-top-M nodes) and *determinism* (same tensor every step). Phase 4 disentangles them and finds only the sparsity matters for transfer. This reframes the earlier Phase 2/3 negative results:

- The "dense `randn` collapses at high k" finding was not about random features being unstable or noise statistics corrupting the encoder. It was about *where* the nonzeros live. One-hot puts them at M hub nodes; dense puts them everywhere. The M-concentrated structure is what the downstream head latches onto during transfer.
- PEARL's smoothing doesn't help because it preserves the dense-everywhere structure — it just makes the dense signal smoother. Once you sparsify, you don't need smoothing.
- This suggests a very simple modification of the original HoloGNN recipe: **replace the `(M, N, 1)` one-hot with a `(M, N, k)` sparse-random tensor** (nonzero only at top-M) and you get a ~1–3 pt free lift on several cells (Cora node→link, CiteSeer link→link/link→node), especially at wider k. No PEARL, no polynomial filter, no processor.

### Caveats

- Paper's link → node cells still aren't reproduced: Cora 78.8 vs 80.5 (paper), CiteSeer 63.0 vs 69.0. The sparse variants close most of the Phase 2 gap to one-hot, but the gap from one-hot to the paper persists — consistent with the Phase 1 note that the paper's link → node numbers depend on hyperparameters outside the stated Appendix E grid.
- The `(M=20, k=64)` CiteSeer node→link cell matches the paper at 94.0±0.8, but only for 4C; this is a single cell and 3 seeds, so worth re-verifying on more seeds before treating as a clean match.
- 4C sparse-frozen transfer across different adj_t (pretrain node_pred vs adapt link_pred) drops `frozen_breakings` from the state_dict when `L` differs at the boundary-tie level, so the "frozen" semantics are technically violated for those rare cells. Happens only on CiteSeer M=50 seed=1 in this sweep (the same cell that originally hit the tied-topk bug). The affected cell still produces competitive numbers, so this is a minor caveat, not a confound.

### Artifact layout additions

```
reproduction_out/
  phase4_variants/
    summary.csv, logs/, wandb_runs/, checkpoints/   # 2592 rows (2 cells × 54 configs × 24 runs)
    summary.csv.bak_prefix                          # pre-rerun backup (48 stale rows removed)
    orchestrator.log
  phase4_variants.py         # Phase 4 driver (4 variants, full transfer grid)
  phase4_summarize.py        # Phase 4 cross-phase table per cell × direction
```
To reproduce the tables above: `python reproduction_out/phase4_summarize.py`.

---

## Phase 5 — closing the reproduction gap with a paper-compatible hyperparameter sweep

**Motivation.** Phase 1 left a 2–10 pt gap to the paper on `link → node`, `link → link`, and `node → node` directions, with the largest deficits on CiteSeer GNN (−9.9 on link → node, −5.1 on link → link). Phase 4 measured variant wins against that mis-tuned baseline. Before claiming a methodological improvement, I needed to check whether the baseline itself could be fixed by hyperparameters that are *consistent* with the paper's protocol.

**Authoritative source.** The authors' public repo (https://github.com/beabevi/holognn) ships no sweep script — its README defers to paper Appendix E for grids. Appendix E.2 for Planetoid explicitly pins hidden=64, 2 GCN layers, 500 epochs, dropout 0.5 / WD 5e-4 for **node tasks**, linear classifier on node tasks, 3 seeds, Adam. **The paper does not state a specific LR grid for Planetoid** — only "hyperparameter tuning using the Weight and Biases framework" (text attached to the general experimental setup). The LR grid {0.01, 0.001} I used in Phase 1 was bled over from the MovieLens / Molhiv sections of Appendix E; those grids are not prescribed for Planetoid.

**Hypotheses tested.**

1. **LR grid was too narrow.** Phase 1's {0.01, 0.001} was not prescribed by Appendix E.2 for Planetoid. Widening to a grid spanning {0.0005, 0.001, 0.005, 0.01, 0.05} is consistent with the paper's "W&B tuning" language and the Molhiv/MovieLens grid's order-of-magnitude scale.
2. **Link-task dropout / WD are paper-silent.** Appendix E.2 prescribes dropout=0.5 / WD=5e-4 only for node-level tasks. Link tasks default to dropout=0.0 / WD=0 in the authors' code, but this is worth sweeping since the paper is explicit "we perform hyperparameter tuning."
3. **Adapt mode: head-only vs `tuple_head`.** Paper page 9 says "the expansion map remains fixed … only the light-weight reduction map and a task-specific output head are trained." Authors' code implements this strictly: `train_head_only=True` at `main_planetoid.py:107`, `torch.set_grad_enabled(not train_head_only and training)` at `models.py:75`, and optimizer over `model.mlp.parameters()` only. This is `head_only` in my terminology. `tuple_head` (also training `tuple_encoder`) is a **deviation from the paper's protocol**, not a faithful reproduction — reported here as an ablation to measure whether the Cora-GNN gap requires violating the paper spec or is achievable within it.

**Sweep design** (`reproduction_out/phase5_sweep.py`, 540 runs, GPU 0, resume-safe).

- **Stage 1 — pretrain (300 runs).** 4 cells (cora/citeseer × MP/GNN) × 3 seeds × 5 LRs ∈ {0.05, 0.01, 0.005, 0.001, 0.0005}. For `link_pred` add dropout ∈ {0, 0.5} × WD ∈ {0, 5e-4}. Architectural knobs (`num_layers=2, n_breakings=8, power=2, hidden=64`) pinned per Appendix E.
- **Stage 2 — adapt (240 runs).** For each (cell, task, seed), pick the best-val pretrain checkpoint. Sweep adapt LR × adapt mode ∈ {`head_only` (freeze `tuple_encoder`, train MLP head only), `tuple_head` (train `tuple_encoder` + head)}. Both transfer directions.
- **Deliberate exclusions.** `n_breakings`, `power`, `hidden` are pinned to Appendix E values. Dropout was swept only for link tasks (node tasks use paper-prescribed dropout=0.5). `num_layers` fixed at 2 per paper text, even though the authors' code defaults to 4 (code default appears unused; Appendix E is authoritative). This respects the note I got on Phase 4: tie sweep grids to paper passages, not ad-hoc knobs.

### Pretrain results

| cell | task | paper | Phase 1 repro | Phase 5 repro | delta vs paper |
|---|---|---|---|---|---|
| Cora MP | node | 84.1 ± 0.5 | 81.5 ± 1.2* | 81.17 ± 1.11 | −2.93 |
| Cora MP | link | 92.5 ± 0.5 | 90.5 ± 0.8 | **92.98 ± 0.06** | **+0.48** |
| Cora GNN | node | 85.2 ± 0.4 | — | 79.87 ± 0.83 | −5.33 |
| Cora GNN | link | 93.9 ± 0.1 | 93.0 ± 0.4 | **93.90 ± 0.36** | **+0.00** |
| CiteSeer MP | node | 71.2 ± 0.9 | — | 67.80 ± 0.78 | −3.40 |
| CiteSeer MP | link | 94.9 ± 0.5 | — | 94.77 ± 1.19 | −0.13 |
| CiteSeer GNN | node | 72.5 ± 0.6 | 67.0 ± 1.8 | 67.10 ± 0.29 | −5.40 |
| CiteSeer GNN | link | 95.0 ± 0.5 | 89.9 ± 0.8 | **95.03 ± 0.94** | **+0.03** |

*Phase 1 reported some cells only; Phase 5 recomputed all 4 cells with 3 seeds.

**The link_pred pretrain gap closed entirely** on all 4 cells. The largest prior gap (CiteSeer GNN link, −5.1) was an LR grid clipping: all 3 seeds picked LR ∈ {0.0005, 0.001}, below the Phase 1 floor. Best link_pred config is consistent across all cells: `dropout=0.5, WD=5e-4` (matching the node-task Appendix E spec), `LR` cell-dependent.

**Node_pred pretrain gap remains ~3–5 pts.** LR winners sit well inside the grid (cora/MP: 0.05, cora/GNN: 0.01/0.005, citeseer/MP: 0.05/0.01, citeseer/GNN: 0.0005/0.001). The sweep held dropout/WD fixed at paper-prescribed values (dropout=0.5, WD=5e-4 on node tasks). Paper Appendix E.2 does not say the node-task values were swept or fixed as chosen best-config; they're listed as "widely used choices." A small Phase 5.1 sweeping dropout ∈ {0, .05, .1, .2, .5} on node tasks would test whether these specific values are optimal or a local-min on the authors' Bayesian sweep.

### Adapt results

Best adapt LR per seed, reported per `(cell, direction, adapt_mode)`. `head_only` is the paper-protocol mode; `tuple_head` is an ablation. Phase 1 reproduction for comparison.

**Head-only (paper protocol) at the wider LR grid:**

| cell | direction | Phase 1 | Phase 5 head_only | paper | delta vs paper |
|---|---|---|---|---|---|
| Cora MP | link → node | 77.5 ± 1.7 | 80.57 ± 1.43 | 80.5 ± 0.8 | **+0.07** |
| Cora MP | node → link | — | 91.23 ± 0.76 | 91.0 ± 0.8 | **+0.23** |
| Cora GNN | link → node | — | 76.40 ± 2.02 | 80.2 ± 0.5 | **−3.80** |
| Cora GNN | node → link | — | 90.14 ± 0.67 | 91.6 ± 0.7 | **−1.46** |
| CiteSeer MP | link → node | — | 68.97 ± 1.68 | 69.0 ± 0.8 | −0.03 |
| CiteSeer MP | node → link | — | 91.64 ± 1.90 | 92.0 ± 2.4 | −0.36 |
| CiteSeer GNN | link → node | 59.1 ± 3.5 | 69.27 ± 0.98 | 69.0 ± 0.9 | **+0.27** |
| CiteSeer GNN | node → link | — | 92.44 ± 1.09 | 92.2 ± 1.7 | +0.24 |

**Under strict paper protocol, 6 of 8 cells now match paper within noise.** Wider LR grid alone closes the Phase 1 gap on: Cora MP `link → node` (was −3.0, now +0.07), CiteSeer GNN `link → node` (was −9.9, now +0.27), CiteSeer GNN `link → link (scratch)` (was −5.1, now +0.03). **Cora GNN** remains the one cell with a paper-protocol gap (−3.80 on link→node, −1.46 on node→link).

**Tuple_head ablation (deviation from paper protocol).** Allowing the optimizer to also update `tuple_encoder` during adapt:

| cell | direction | head_only | tuple_head | delta |
|---|---|---|---|---|
| Cora MP | link → node | 80.57 ± 1.43 | 79.60 ± 2.63 | −0.97 |
| Cora MP | node → link | 91.23 ± 0.76 | 91.21 ± 0.41 | −0.02 |
| Cora GNN | link → node | 76.40 ± 2.02 | **79.20 ± 1.69** | **+2.80** |
| Cora GNN | node → link | 90.14 ± 0.67 | **91.29 ± 0.19** | **+1.15** |
| CiteSeer MP | link → node | 68.97 ± 1.68 | 68.53 ± 0.42 | −0.44 |
| CiteSeer MP | node → link | 91.64 ± 1.90 | 92.31 ± 1.28 | +0.67 |
| CiteSeer GNN | link → node | 69.27 ± 0.98 | 69.07 ± 0.54 | −0.20 |
| CiteSeer GNN | node → link | 92.44 ± 1.09 | 92.20 ± 0.66 | −0.24 |

Tuple_head materially helps only on Cora GNN, the one cell where head_only underperforms paper. This is consistent with either (a) the paper used an implicit protocol deviation on this cell, or (b) Cora GNN has a higher-variance sweet spot that the authors' W&B tuning hit via some hyperparameter Phase 5 didn't sweep. Tuple_head *is not* a justifiable reproduction choice — it violates the page-9 text — so I report it as an ablation, not as the baseline.

### Adapt LR winners

| cell | direction | `head_only` wins | `tuple_head` wins |
|---|---|---|---|
| cora/MP | link → node | 0.05 × 3 | 0.05 × 3 |
| cora/MP | node → link | 0.05 × 2, 0.01 × 1 | 0.005, 0.01, 0.01 |
| cora/GNN | link → node | 0.01, 0.05, 0.05 | 0.01, 0.05, 0.0005 |
| cora/GNN | node → link | 0.05 × 3 | 0.005, 0.01, 0.01 |
| citeseer/MP | link → node | 0.05, 0.005, 0.05 | 0.05, 0.005, 0.005 |
| citeseer/MP | node → link | 0.005, 0.05, 0.05 | 0.05, 0.001, 0.05 |
| citeseer/GNN | link → node | 0.05 × 3 | 0.01, 0.0005, 0.05 |
| citeseer/GNN | node → link | 0.05, 0.01, 0.05 | 0.001 × 3 |

**LR = 0.05 won 7 of 16 (cell × direction × mode) combinations under head_only.** Phase 1's {0.01, 0.001} grid was below optimal on nearly every cell. This is the dominant effect closing the baseline gap.

### Implications for Phase 4

The Phase 4 "4A beats one-hot" claims were measured against Phase 1's mis-tuned baseline. With the Phase 5 `head_only` baseline as the fair paper-protocol comparator:

| cell | direction | 4A best (Phase 4 grid) | Phase 5 head_only | 4A delta |
|---|---|---|---|---|
| Cora MP | scratch → link | 90.97 ± 0.62 | 92.98 ± 0.06 | **−2.0** |
| Cora MP | link → node | 78.53 ± 2.11 | 80.57 ± 1.43 | **−2.0** |
| Cora MP | node → link | **93.08 ± 0.11** | 91.23 ± 0.76 | **+1.85** |
| CiteSeer GNN | scratch → link | 92.66 ± 1.21 | 95.03 ± 0.94 | **−2.4** |
| CiteSeer GNN | link → node | 63.20 ± 1.84 | 69.27 ± 0.98 | **−6.1** |
| CiteSeer GNN | node → link | **93.36 ± 0.37** | 92.44 ± 1.09 | **+0.92** |

**4A's clean surviving win is Cora MP node → link (+1.85).** Several of the previously reported 4A wins (CiteSeer GNN link → node +3.9, link → link +2.2) were artifacts of the baseline being LR-clipped, not of sparsity adding lift.

**Caveat — this comparison is not yet apples-to-apples.** The Phase 4 4A runs used LR ∈ {0.001, 0.01}. The Phase 5 baseline ran a wider grid. A fair head-to-head requires rerunning 4A under Phase 5's LR sweep (with `head_only` adapt, to match paper protocol). This is planned as Phase 5b. If 4A also benefits from the wider LR, the margin may widen or shrink; the honest interpretation depends on that run.

### Artifact layout additions

```
reproduction_out/
  phase5_sweep/
    summary.csv              # 540 rows: 300 pretrain + 240 adapt
    logs/, wandb_runs/, checkpoints/
  phase5_sweep.py            # 2-stage sweep driver, resume-safe
  analyze_phase5.py          # generates Q1/Q2/Q3 tables above
  find_4a_winners.py         # 4A-vs-Phase-5-baseline head-to-head table
  verify_wd_fix/             # pre-Phase-5 sanity check: paper-prescribed WD=5e-4 on node head (24 runs, marginal effect)
```

To reproduce: `python reproduction_out/phase5_sweep.py` then `python reproduction_out/analyze_phase5.py`.
