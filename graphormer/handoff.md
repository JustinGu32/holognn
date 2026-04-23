# PEARL-Graphormer-Holo — Session Handoff

## Current state

- **Branch**: `pearl-graphormer` (from `main`). Changes untracked — commit before next session.
- **Conda env**: `graphormer` (at `/lfs/ampere7/0/justingu/miniconda3/envs/graphormer/`). Cloned from `graph_gen` then upgraded to:
  - `torch 2.7.1+cu118`
  - `torch_sparse 0.6.18+pt27cu118`
  - `torch_scatter 2.1.2+pt27cu118`
  - `pandas`, `sentence-transformers` (added for MovieLens preprocessing)
- **Core code under `graphormer/`**:
  - `pe.py` — `HoloPEARL` (PEARL PE on HoloGNN's `adj_t`)
  - `layers.py` — `EdgePEEncoder`, `GraphormerLayer` (uses `torch.nn.attention.flex_attention` with `score_mod`), `GraphormerStack`
  - `models.py` — `GraphormerHolo`, `PlanetoidGraphormerEncoder` (identity), `GraphormerClassifier`
  - `main_planetoid.py` — includes `--encoder_layers` flag; `encoder_layers>0` uses parent's `PlanetoidEncoder` (4-layer GCN by default)
  - `main_movielens.py` — uses parent's `MovieLensEncoder` (BipartiteSAGE) by default
  - `implementation.md`, `README.md`

## Results so far (pretrain only)

| Dataset/Task | Config | Test @ Best Val | Baseline/SOTA |
|---|---|---|---|
| Cora link_pred (no encoder) | `M=20`, bias | 0.59–0.65 | ~0.80 |
| Cora link_pred + 2L-GCN encoder | `M=20`, bias, lr=0.001 | **0.68** | ~0.80 |
| MovieLens movie_movie | `M=20`, bias, lr=0.001, 200 epochs | **0.9581** (peak 0.9661) | ~0.989 |

**Gap story**: both datasets leave a meaningful gap to SOTA. MovieLens has ~4× the error rate of the ~0.989 baseline.

**Important reframing from the user at end of session**: *HoloGNN's contribution is strong **adaptation**, not strong pretraining.* Our pretrain accuracies are what matters less; the real evaluation is **pretrain on task A → adapt to task B → compare adapt accuracy to baselines on B**. None of our adapt runs have been executed yet. Fixing this should come first next session.

## Key architectural decisions (for continuity)

1. **FlexAttention** (`torch.nn.attention.flex_attention`) via `torch.compile`. Grad-carrying PE bias works (needed torch 2.7; 2.5 errors with "Captured buffers that require grad are not yet supported").
2. **`node_in_dim`** matches `gf_d_model` when `encoder_layers > 0` (encoder produces d_model-dim features), else matches `dataset.num_features`.
3. **M axis** preserved end-to-end through the transformer and collapsed only in the reduction map (`mean(0)` for one group). This is deliberate and matches the HoloGNN reduction-map story.
4. **No `frozen_random_breakings`** — PEARL resamples `W` every forward pass.
5. **Emergency patches reverted** — `pe_ln`, `input_ln`, `bias_scale`, `residual=True` in DenseGIN, `gin_layers=1` default. Reverted because the encoder addition (`encoder_layers=2+`) fixed the underlying training stall. Current code matches the original plan spec + encoder.

## Artifacts

- **Checkpoints** saved by wandb offline runs:
  - `~/.cache/wandb/wandb/offline-run-20260422_201021-zuzusv6v/files/graphormer-movie_movie.pt` (50-epoch MovieLens)
  - `~/.cache/wandb/wandb/offline-run-20260422_201338-mm4d60c4/files/graphormer-movie_movie.pt` (200-epoch MovieLens, **best val 0.9669 @ epoch 199, test 0.9581**)
- **Logs** in `graphormer_sanity_run/`:
  - `pretrain.log` (original stalled Cora bias run)
  - `pretrain_concat.log`, `pretrain_bias_scaled.log`, `pretrain_both.log` (Cora variants A/B/C)
  - `pretrain_d_encoder2.log`, `pretrain_d_lr001.log` (Cora with GCN encoder)
  - `movielens_mm.log` (50-epoch), `movielens_mm_200.log` (200-epoch)

## Next steps (in order)

### 1. Commit current work

```
git add graphormer/
git commit -m "PEARL-Graphormer-Holo: initial pretrain pipeline + FlexAttention"
```

The branch has no commits on top of `main` yet. Commit before sweeping so we can bisect if a sweep breaks something.

### 2. Run the pretrain → adapt evaluation on MovieLens

This is the real evaluation. Load the 200-epoch checkpoint and adapt to a different task with `train_head_only=True`:

```
# Adapt to user_movie_user using the pretrained movie_movie expansion
source /lfs/ampere7/0/justingu/miniconda3/etc/profile.d/conda.sh && conda activate graphormer
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python -m graphormer.main_movielens \
  --task user_movie_user \
  --pretrained_path ~/.cache/wandb/wandb/offline-run-20260422_201338-mm4d60c4/files/graphormer-movie_movie.pt \
  --pe_num_samples 20 --gf_d_model 64 --pe_injection bias \
  --lr 0.001 --n_epochs 200 --seed 42
```

And the symmetric direction: pretrain on `user_movie_user`, adapt to `movie_movie`. Compare adapt test accuracy to baselines on these tasks.

**Caveat**: the checkpoint was saved from a `Classifier` with `out_dim=1`. Adaptation drops `mlp.*` keys on load; the head gets re-initialized. Expansion map (PEARL + transformer) stays frozen via `train_head_only=True`.

### 3. Close the MovieLens pretrain gap (if time)

Levers, roughly in expected-impact order:
- `M=100` instead of 20 (matches parent + PEARL paper; ~5× memory for attention bias, doable on 80GB A100)
- `--n_epochs 500` or more (parent default is 1500; loss was still decreasing at 200)
- `--edge_pe_mode mlp` (per-head learned bias)
- Sweep lr, weight decay, `gf_n_layers`, `gf_d_model`

### 4. Planetoid adapt runs

Pretrain on `link_pred` with `encoder_layers=2 --lr 0.001`, then adapt to `node_pred`. Use `--pretrained_path`. Same pattern as MovieLens.

### 5. Optional: investigate Cora gap separately

Cora pretrain ceiling at ~0.68 test AUC (vs ~0.80 baseline) is a separate issue — small dataset, easy overfit. Not blocking; revisit after MovieLens adapt story is clear.

## Gotchas to remember

- **FlexAttention needs `d_head >= 16`**: so `gf_d_model / gf_num_heads >= 16`. Default `d_model=64, num_heads=4` is exactly at the minimum.
- **`pe_gin_layers=3`** oversmooths without residuals (cos-sim ~0.97 between random nodes). The encoder masks this at pretrain time, but if experimenting with "PEARL-only" (no encoder) again, drop to `gin_layers=1`.
- **Background tasks die on Claude session close** (they're children of the Claude process). Use `nohup setsid` or tmux for long runs that need to survive.
- **MovieLens task at early epochs**: val accuracy literally sits at 0.5000 for ~35 epochs before discriminative training kicks in. Don't kill early runs — this is expected warmup behavior.
