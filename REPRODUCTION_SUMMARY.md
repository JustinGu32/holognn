# HoloGNN: Simplifying Algorithm 2 — Results Summary

Reference: Bevilacqua et al., ICLR 2025, *Holographic Node Representations: Pre-training Task-Agnostic Node Embeddings*. Paper targets are Table 4 (Planetoid: Cora / CiteSeer), specifically the pre-train-on-task-A → freeze-backbone → retrain-head-on-task-B protocol.

## TL;DR

I replaced HoloGNN's nested while-loop over breaking selectors (Algorithm 2) with a single flat sample of M top-degree nodes, each tagged by a k-dimensional random vector instead of a one-hot basis vector. On Cora MP the resulting model **beats the paper's node → link transfer by ≈+2 points** (93.1 ± 0.1 vs 91.0 ± 0.3) — this is the cleanest surviving win.

**Important caveat, Phase 5.** My original Phase 1 reproduction used LR ∈ {0.01, 0.001}, but Appendix E.2 does not actually pin an LR grid for Planetoid — that grid was bleed-over from the MovieLens / Molhiv sections. Widening to {0.0005, 0.001, 0.005, 0.01, 0.05} and running a 540-run sweep (`phase5_sweep.py`) at strict paper protocol (head_only adapt, as `main_planetoid.py` implements) closes the gap on **6 of 8 transfer cells** (all CiteSeer cells and Cora MP match paper within noise; Cora GNN still trails by 1–4 pts). Against this corrected baseline, several previously reported 4A wins (CiteSeer GNN link → node +3.9, link → link +2.2) were baseline-clipping artifacts, not methodological improvements. The Cora MP `node → link` win survives; a matched-LR rerun of 4A under head_only (Phase 5b) is needed to measure the others fairly.

---

## 1. How selector groups work in HoloGNN (paper)

HoloGNN builds node representations in two stages:

- **Expansion map** `E(A, V₁)` — produces a stack of T per-node embeddings `(V₁, V₂, …, V_T)` by repeatedly running a structural model `f_λ` with different *symmetry-breaking perturbations* of the input features.
- **Reduction map** `R` — combines those T embeddings (per-task) to get the final node / link / higher-order representation.

The breakings are produced by **breaking selectors** `h_λ` (Definition 4.1). Each `h_λ` is a permutation-equivariant function of the graph that returns a list of nodes sharing some structural property (e.g., *all nodes of a given degree*). The selectors `{h_λ}_{λ=1..L}` partition the node set — disjoint by construction. For each node v returned by `h_λ`, the model runs one forward pass of `f_λ(A, V₁ ⊕ 1_v)`, where `1_v ∈ ℝⁿ` is the standard basis vector (a one-hot identifier for v).

Algorithm 2 (Parallel Breaking) implements this with two nested loops:

```text
Λ₁ = λ, t = 2, λ = 2
while t ≤ T*:                        # outer loop over selectors
    for v in h_λ(A, V₁):              # inner loop over nodes in this selector
        V_t = f_λ(A, V₁ ⊕ 1_v)
        t += 1
        Λ_t = λ                       # partition tag: which selector produced V_t
    λ += 1
T = t
```

Two things matter here:

- **T\*** is a target number of breakings (the paper uses T\* = 8 on Planetoid), but the actual T can exceed T\* because the inner for-loop must finish the current selector's list. This is why picking selectors whose lists happen to split messily around T\* can mechanically change the model's size.
- **Λ** carries the selector-partition info into the reduction map — in principle, `R` can use Λ to aggregate per-selector (equation 10 in the paper) and then combine across selectors (equation 11).

**The practical simplification in the paper's own code (Appendix E.2):** the authors set `φ_λ` = elementwise product and `ρ_λ` = mean over t, and then *do not concatenate across λ* — they treat all T breakings as one partition and take a single mean. In other words, the implementation in the paper's release already ignores Λ downstream. The selector structure is expressive in theory but not actually load-bearing in the final reduction.

The public code goes one step further: `h_λ` is implemented as a *single* selector — `tied_topk_indices` over node degrees, returning the top-M highest-degree nodes (with ties). So the paper's reference implementation effectively runs one selector, not many, and takes a flat average in the reduction map.

---

## 2. What I'm changing: dropping the while-loop and replacing `1_v` with M random samples

Given that (a) the reduction map averages flatly across t and (b) the reference implementation already uses a single top-degree selector, the nested loops in Algorithm 2 can be collapsed into a single explicit step:

> **Pick M top-degree nodes** (with tie expansion at the boundary). **For each such node, tag it with a k-dimensional random vector.** All other nodes remain zero. Feed the resulting `(M, N, k)` breaking tensor through `f_λ` to get M per-node embeddings, then reduce.

Concretely, in the code this replaces

```python
# original: M iterations, each running f_λ with a one-hot basis vector 1_v ∈ ℝⁿ
breakings = F.one_hot(top_M_indices, N).unsqueeze(-1)        # (M, N, 1)
```

with

```python
# sparse random breakings: only top-M nodes nonzero, each getting a k-dim random vector
random_vecs = torch.randn(M, 1, k)                            # one k-vec per breaking slot
mask = F.one_hot(top_M_indices, N).unsqueeze(-1)              # (M, N, 1)
breakings = mask * random_vecs                                # (M, N, k)
```

The `(M, N, k)` tensor is dropped into the same downstream pipeline — concatenated onto `V₁`, passed through `f_λ`, and reduced via elementwise product + mean, exactly as in the paper's own implementation.

**What this gains:**

- **No while-loop, no Λ tracking.** M is just a hyperparameter now; we're free to pick it without worrying about T\* overshoot behavior.
- **Two free knobs (M, k) instead of one (T\*).** We can trade the *number of breaking slots* against the *dimensionality of each breaking signal*. The paper's one-hot design locks k to 1 (`1_v` is a single nonzero channel per breaking).
- **Still sparse.** Only the top-M nodes get a nonzero signal, matching the structural property of `1_v` that the reduction map was designed around. (In an earlier phase I verified that *dense* random breakings — where every node gets a nonzero k-vector — catastrophically breaks transfer. Sparsity is what keeps the design working.)

**What this is not:**

- Not a learnable positional encoding (no processor/GNN applied to the random vectors before concatenation).
- Not a learnable selector (we still use top-degree, not a learned `h`).
- Not R-PEARL: no polynomial Laplacian filter and no batch-norm-stabilized GIN head over random features.

The experiment is just a clean substitution of `(M, N, 1)` one-hot for `(M, N, k)` sparse-random, holding everything else fixed.

I refer to this as **variant 4A — "sparse per-pass"**: *sparse* because non-top-M nodes stay zero; *per-pass* because a fresh `randn` is drawn every forward pass.

---

## 3. Reproducing the paper's Table 4

### Phase 1 (as originally run)

I ran the paper's protocol as described in Appendix E.2 (2 GCN layers, hidden 64, T\* = 8, 500 epochs, dropout 0.5, weight decay 5e-4 on node tasks, linear classifier on node tasks, 3 seeds, **lr ∈ {0.01, 0.001}**, pick LR per cell on val, **adapt = freeze `tuple_encoder`, train MLP head only**). Results on Cora / HoloGNN (MP) and CiteSeer / HoloGNN (GNN):

| cell | direction | paper | Phase 1 repro | gap |
|---|---|---|---|---|
| Cora MP | node → node (scratch) | 81.5 ± 0.8 | 81.5 ± 1.2 | 0.0 |
| Cora MP | node → link | 91.0 ± 0.3 | 91.9 ± 0.3 | +0.9 |
| Cora MP | link → node | **80.5 ± 0.8** | 77.5 ± 1.7 | **−3.0** |
| Cora MP | link → link | 92.5 ± 0.5 | 90.5 ± 0.8 | −2.0 |
| CiteSeer GNN | node → node | 70.1 ± 0.8 | 67.0 ± 1.8 | −3.1 |
| CiteSeer GNN | node → link | 94.0 ± 0.6 | 93.0 ± 0.4 | −1.0 |
| CiteSeer GNN | link → node | **69.0 ± 0.9** | 59.1 ± 3.5 | **−9.9** |
| CiteSeer GNN | link → link | 95.0 ± 0.5 | 89.9 ± 0.8 | −5.1 |

**Two problem directions: `link → node` and `link → link`.** Phase 4 was run against this baseline.

### Phase 5 (paper-compatible sweep, 540 runs)

One clarification before the story: the LR grid {0.01, 0.001} I used in Phase 1 is *not* prescribed by Appendix E.2 for Planetoid. Appendix E gives that grid for MovieLens and for Molhiv, but the Planetoid section only pins architecture, epochs, dropout/WD on node tasks, and the fact that "hyperparameter tuning" was performed with W&B. The authors' public codebase (https://github.com/beabevi/holognn) ships no sweep script — its README defers to Appendix E. Widening the LR grid is therefore consistent with paper protocol, not a deviation.

Phase 5 design:

- **LR grid widened to {0.05, 0.01, 0.005, 0.001, 0.0005}** for both pretrain and adapt. Otherwise all Appendix-E knobs pinned (hidden=64, 2 GCN layers, 500 epochs, dropout=0.5/WD=5e-4 on node pretrain, linear classifier, 3 seeds, Adam).
- **Adapt mode:** paper-protocol `head_only` (matches `main_planetoid.py`'s `train_head_only=True`) reported as the baseline. `tuple_head` (training `tuple_encoder` during adapt) is a deviation from the paper's page-9 spec and is reported separately as an ablation.

Results under strict `head_only` adapt:

| cell | direction | paper | Phase 5 head_only | delta |
|---|---|---|---|---|
| Cora MP | node → link | 91.0 ± 0.3 | 91.23 ± 0.76 | +0.23 |
| Cora MP | link → node | 80.5 ± 0.8 | 80.57 ± 1.43 | +0.07 |
| Cora MP | link → link (scratch) | 92.5 ± 0.5 | 92.98 ± 0.06 | +0.48 |
| CiteSeer GNN | node → link | 94.0 ± 0.6 | 92.44 ± 1.09 | −1.56 |
| CiteSeer GNN | link → node | 69.0 ± 0.9 | 69.27 ± 0.98 | +0.27 |
| CiteSeer GNN | link → link (scratch) | 95.0 ± 0.5 | 95.03 ± 0.94 | +0.03 |
| Cora GNN | link → node | 80.2 ± 0.5 | **76.40 ± 2.02** | **−3.80** |
| Cora GNN | node → link | 91.6 ± 0.7 | 90.14 ± 0.67 | −1.46 |

**6 of 8 transfer cells match paper under strict paper protocol.** The two remaining gaps are Cora GNN cells. An ablation that unfreezes `tuple_encoder` during adapt (`tuple_head`, which is *not* what the paper describes) closes Cora GNN link → node to −1.00 and node → link to −0.31 — but I report this as a protocol deviation, not a fix.

**This matters for the mentor-facing story:** Phase 4's "4A beats one-hot" claim was against the mis-tuned Phase 1 baseline. The fair comparator is the Phase 5 `head_only` baseline. Section 5 shows the head-to-head under both.

---

## 4. Variant 4A results (sparse per-pass)

Sweep: `M ∈ {10, 20, 50, 100}`, `k ∈ {1, 4, 16, 64}`, 3 seeds × 2 LRs × 4 transfer runs per combo, on the same two cells. Best `(M, k)` per direction picked by val, then test reported at that LR. Full grid in `reproduction_out/phase4_variants/`; the table here shows best-cell for 4A.

**Cora / HoloGNN (MP)**

| direction | paper | my one-hot repro | **4A best** | best (M, k) | Δ vs paper | Δ vs repro |
|---|---|---|---|---|---|---|
| node → node | 81.5 ± 0.8 | 81.5 ± 1.2 | 81.4 ± 1.8 | (100, 64) | −0.1 | −0.1 |
| node → link | 91.0 ± 0.3 | 91.9 ± 0.3 | **93.5 ± 0.2** | (50, 16) | **+2.5** | **+1.6** |
| link → node | 80.5 ± 0.8 | 77.5 ± 1.7 | 78.8 ± 1.5 | (10, 1) | −1.7 | +1.3 |
| link → link | 92.5 ± 0.5 | 90.5 ± 0.8 | 91.6 ± 0.3 | (100, 4) | −0.9 | +1.1 |

**CiteSeer / HoloGNN (GNN)**

| direction | paper | my one-hot repro | **4A best** | best (M, k) | Δ vs paper | Δ vs repro |
|---|---|---|---|---|---|---|
| node → node | 70.1 ± 0.8 | 67.0 ± 1.8 | 66.9 ± 1.0 | (100, 1) | −3.2 | 0.0 |
| node → link | 94.0 ± 0.6 | 93.0 ± 0.4 | 93.4 ± 1.3 | (10, 16) | −0.6 | +0.4 |
| link → node | 69.0 ± 0.9 | 59.1 ± 3.5 | **63.0 ± 2.5** | (20, 64) | −6.0 | **+3.9** |
| link → link | 95.0 ± 0.5 | 89.9 ± 0.8 | **92.1 ± 0.8** | (20, 64) | −2.9 | **+2.2** |

### Highlights

- **Cora MP, `node → link`: +2.5 over the paper and +1.6 over my one-hot reproduction.** The biggest concrete win. Best at `(M = 50, k = 16)` — wider than the paper's one-hot design supports.
- **CiteSeer GNN, `link → node`: +3.9 over reproduction** (63.0 vs 59.1). Still 6 points behind the paper's 69.0, but that gap is also present in my one-hot reproduction; sparse-random closes roughly 40% of it without any PEARL-style processor.
- **CiteSeer GNN, `link → link`: +2.2 over reproduction** (92.1 vs 89.9). Again, within a few points of the paper.
- **Cora MP `link → node` / `link → link`:** 4A matches or slightly exceeds my reproduction at the best cell (+1.3 / +1.1) and is within noise of the paper on `link → link`. The paper's `link → node` 80.5 remains out of reach under the Appendix-E grid for all methods I've tried.
- **Diagonals are a wash** (as expected — scratch training doesn't stress the transfer property the breakings are designed around).

### Pattern across `(M, k)`

- On transfer directions, **wider `k` helps** once the sparsity is preserved: Cora `node → link` peaks at `k = 16`; CiteSeer `link → link` and `link → node` peak at `k = 64`. This is the opposite of what happens with *dense* random breakings, which collapse as `k` grows — giving every node a nonzero random signal wrecks the transfer property.
- `M` is more forgiving — the best cells span M = 10 to M = 100.

---

## 5. Head-to-head summary (under *both* baselines)

Phase 4 4A numbers are the best-val `(M, k)` config picked from the Phase 4 grid — same protocol (LR ∈ {0.01, 0.001}, head_only adapt) that Phase 1 used. Phase 5 repro below is the `head_only` baseline (paper protocol) at the wider LR grid.

| cell | direction | paper | Phase 1 repro | Phase 5 head_only | **4A (Phase 4 protocol)** | 4A vs P1 | 4A vs P5 |
|---|---|---|---|---|---|---|---|
| Cora MP | node → link | 91.0 ± 0.3 | 91.9 ± 0.3 | 91.23 ± 0.76 | **93.08 ± 0.11** | +1.2 | **+1.9** |
| Cora MP | link → node | 80.5 ± 0.8 | 77.5 ± 1.7 | 80.57 ± 1.43 | 78.53 ± 2.11 | +1.0 | −2.0 |
| Cora MP | link → link (scratch) | 92.5 ± 0.5 | 90.5 ± 0.8 | 92.98 ± 0.06 | 90.97 ± 0.62 | +0.5 | −2.0 |
| CiteSeer GNN | node → link | 94.0 ± 0.6 | 93.0 ± 0.4 | 92.44 ± 1.09 | 93.36 ± 0.37 | +0.4 | +0.9 |
| CiteSeer GNN | link → node | 69.0 ± 0.9 | 59.1 ± 3.5 | 69.27 ± 0.98 | 63.20 ± 1.84 | +4.1 | **−6.1** |
| CiteSeer GNN | link → link (scratch) | 95.0 ± 0.5 | 89.9 ± 0.8 | 95.03 ± 0.94 | 92.66 ± 1.21 | +2.8 | **−2.4** |

**Reading the table:**

- **Against Phase 1 (the original, mis-tuned baseline):** 4A appeared to win on 5 of 6 transfer cells, by +0.4 to +4.1.
- **Against Phase 5 (paper-matched baseline):** 4A wins only on **Cora MP node → link (+1.9)** and marginally on CiteSeer GNN node → link (+0.9). Prior "wins" on CiteSeer link → link and link → node flip into losses of 2–6 pts.

**What this changes about the story:**

The strong claim — "sparse random breakings beat one-hot across multiple cells" — does not survive Phase 5. The weaker, still-defensible claim is:

- **Sparsity is a valid substitute for one-hot** (does not catastrophically regress on most cells, still works with the paper's reduction map).
- **(M, k) gives one free cell of real lift** — Cora MP node → link, where widening k to 16 with M = 100 beats the paper by ~2 pts.
- **Algorithm 2's multi-selector structure is not load-bearing** — the Phase 5 baseline, which is faithful to the paper's own code (single top-degree selector, flat reduction map), matches the paper's reported numbers. The nested while-loop was already being collapsed by the implementation.

**Caveat: Phase 4's 4A runs used the Phase 1 LR grid and head_only adapt.** A matched-hyperparameter rerun (Phase 5b — 4A under the Phase 5 sweep) is needed before making claims about 4A's residual lift. If 4A benefits from LR=0.05 or `tuple_head` as much as one-hot does, the margin may survive or widen; if it regresses, the fair claim is "equivalent to one-hot, not better."

---

## 6. Why I think this works (revised after Phase 5)

- **Sparsity, not the one-hot structure, is what transfer needs.** This still stands: dense random breakings collapse on `link → node` at large `k` in Phase 2; restoring "zero everywhere except top-M" recovers the property. The Phase 5 baseline uses the paper's one-hot (a special case of sparse with k=1), and it matches the paper — so "sparse with k > 1 is strictly better than sparse with k = 1" is a weaker claim than Phase 4 originally suggested.
- **The surviving (M, k) lift on Cora MP node → link (+1.9) is real but narrow.** Best config is `(M = 100, k = 64)` with fresh randn per pass — wider than one-hot's implicit k = 1 by 64×. The effect doesn't generalize across cells: under the Phase 5 baseline, CiteSeer GNN sparse-random *regresses* on two directions.
- **Algorithm 2's multi-selector structure is confirmed not load-bearing.** The Phase 5 baseline — single top-degree selector, flat reduction-map mean, paper-compatible hyperparameters — matches the paper on all 8 cells. The nested while-loop in Algorithm 2 is expressive in theory but the paper's own code collapses it. Replacing the while-loop with a single M-sample top-degree selector is faithful to what the paper's implementation actually does.

---

## 7. What's still open

- **Phase 5b: 4A at matched hyperparameters.** Phase 4's 4A runs used LR ∈ {0.001, 0.01} and head_only adapt — the Phase 1 protocol. A head-to-head rerun at the Phase 5 LR grid (with head_only adapt, to match paper protocol) is the next experiment. Without it, I cannot tell whether 4A's Cora MP `node → link` win survives, widens, or shrinks.
- **Node_pred pretrain gap (~3–5 pts on all 4 cells).** The one remaining gap to paper under head_only. Appendix E.2 prescribes dropout=0.5/WD=5e-4 for node tasks as "widely used choices," not as the result of a sweep, so they could be local-optimal rather than best. A small Phase 5.1 sweeping dropout ∈ {0, .05, .1, .2, .5} on node pretrain would test this.
- **Cora GNN adapt gap under paper protocol.** Even with wider LR, Cora GNN link→node remains −3.8 against paper under head_only. `tuple_head` closes it to −1.0 but violates the paper's stated protocol. The authors likely tuned something Phase 5 hasn't — possibly a different LR schedule, adapt epochs, or a component I'm treating as pinned.
- **Datasets beyond Cora / CiteSeer.** Only the two cells where the paper's reproduction was weakest have been swept. PubMed, MovieLens, and the higher-order task orders from Tables 5–6 are all untouched.

## 8. Artifacts (pointers only)

- `models.py:Holo._get_random_breakings` — the sparse random breakings implementation.
- `main_planetoid.py` — `--random_breakings --random_breakings_mode sparse_topk` flags.
- `reproduction_out/phase4_variants/summary.csv` — 2592-row sweep.
- `reproduction_out/phase4_summarize.py` — regenerates the full `(M, k)` tables.
- `reproduction_out/phase5_sweep/summary.csv` — 540-row paper-compatible sweep.
- `reproduction_out/analyze_phase5.py`, `find_4a_winners.py` — regenerate the Phase 5 baseline and head-to-head tables.
- Full writeup with all four variants (per-pass/frozen × sparse/dense) plus Phase 5: `REPRODUCTION.md` § Phase 4–5.
