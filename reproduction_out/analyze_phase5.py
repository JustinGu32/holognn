"""Analyze phase5_sweep/summary.csv to answer 3 questions:
  Q1 pretrain: does wider LR grid close from-scratch link_pred gap?
  Q2 adapt_mode: does tuple_head close GNN link->node gap?
  Q3 LR winners: do they cluster outside {0.01, 0.001}?
"""
from __future__ import annotations

import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

SUMMARY = Path("/lfs/ampere7/0/justingu/tmp/holognn/reproduction_out/phase5_sweep/summary.csv")

# Paper-reported means for comparison (from REPRODUCTION.md context).
PAPER = {
    ("cora", "power_method", "node_pred"):  (84.1, 0.5),
    ("cora", "power_method", "link_pred"):  (92.5, 0.5),
    ("cora", "gnn",          "node_pred"):  (85.2, 0.4),
    ("cora", "gnn",          "link_pred"):  (93.9, 0.1),
    ("citeseer", "power_method", "node_pred"): (71.2, 0.9),
    ("citeseer", "power_method", "link_pred"): (94.9, 0.5),
    ("citeseer", "gnn",          "node_pred"): (72.5, 0.6),
    ("citeseer", "gnn",          "link_pred"): (95.0, 0.5),
}
# Transfer paper means: (src -> dst)
PAPER_TRANSFER = {
    ("cora", "power_method", "link_pred", "node_pred"): (80.5, 0.8),
    ("cora", "power_method", "node_pred", "link_pred"): (91.0, 0.8),
    ("cora", "gnn",          "link_pred", "node_pred"): (80.2, 0.5),
    ("cora", "gnn",          "node_pred", "link_pred"): (91.6, 0.7),
    ("citeseer", "power_method", "link_pred", "node_pred"): (69.0, 0.8),
    ("citeseer", "power_method", "node_pred", "link_pred"): (92.0, 2.4),
    ("citeseer", "gnn",          "link_pred", "node_pred"): (69.0, 0.9),
    ("citeseer", "gnn",          "node_pred", "link_pred"): (92.2, 1.7),
}


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


rows = []
with SUMMARY.open() as f:
    r = csv.DictReader(f)
    for row in r:
        rows.append(row)

pretrain = [r for r in rows if r["stage"] == "pretrain"]
adapt = [r for r in rows if r["stage"] == "adapt"]

print(f"total rows: {len(rows)}  pretrain: {len(pretrain)}  adapt: {len(adapt)}")

# ----- Q1 pretrain: best-val pick per (cell, task, seed) across hyperparams -----
# group by (dataset, sb, task, seed), pick max best_val
best_pretrain = {}   # (ds, sb, task, seed) -> row
for r in pretrain:
    key = (r["dataset"], r["sb"], r["task"], r["seed"])
    bv = fnum(r["best_val"])
    if bv is None:
        continue
    cur = best_pretrain.get(key)
    if cur is None or bv > fnum(cur["best_val"]):
        best_pretrain[key] = r

print("\n=== Q1: Pretrain test@best-val (mean±std over 3 seeds) vs paper ===")
print(f"{'cell':32s} {'task':10s} {'repro':>14s} {'paper':>14s} {'delta':>8s} {'best_LR_per_seed'}")
q1_groups = defaultdict(list)
lr_winners = defaultdict(list)
for key, r in best_pretrain.items():
    ds, sb, task, seed = key
    q1_groups[(ds, sb, task)].append((seed, fnum(r["test_at_best_val"]), fnum(r["lr"]),
                                       fnum(r["dropout"]), fnum(r["weight_decay"])))
    lr_winners[(ds, sb, task)].append(fnum(r["lr"]))

for (ds, sb, task), seeds in sorted(q1_groups.items()):
    tests = [s[1] * 100 for s in seeds]
    m, sd = stats.mean(tests), stats.pstdev(tests) if len(tests) > 1 else 0.0
    paper_m, paper_s = PAPER[(ds, sb, task)]
    delta = m - paper_m
    lrs = [f"{s[0]}:lr={s[2]:g}" + (f",d={s[3]:g},wd={s[4]:g}" if task == "link_pred" else "") for s in seeds]
    print(f"{ds+'/'+sb:32s} {task:10s} {m:6.2f}±{sd:4.2f}  {paper_m:6.2f}±{paper_s:4.2f}  {delta:+7.2f}  {lrs}")

# ----- Q2 adapt: by (cell, direction, adapt_mode) pick best adapt_LR per seed by val -----
# adapt rows have pretrain_label column -> trace to pretrain task to get "from" task.
# Simpler: use the `task` field == destination task. Source = other task.
# But we also need to distinguish direction — look at pretrain_label string.
def src_task_from_label(lab):
    # format: ..._from-<src>_to-<dst>_...
    import re
    m = re.search(r"from-([^_]+_[^_]+)_to-", lab)
    if m:
        # src is captured fragment like "node_pred" or "link_pred"
        return m.group(1)
    return None


# rebuild: for adapt rows, group by (ds, sb, src, dst, seed, adapt_mode) -> pick best val -> get test
adapt_picks = defaultdict(dict)  # (ds,sb,src,dst,mode) -> {seed: (test, lr)}
for r in adapt:
    src = src_task_from_label(r["label"])
    dst = r["task"]
    if src is None:
        continue
    key = (r["dataset"], r["sb"], src, dst, r["adapt_mode"])
    seed = r["seed"]
    bv = fnum(r["best_val"])
    if bv is None:
        continue
    cur = adapt_picks[key].get(seed)
    if cur is None or bv > cur[2]:
        adapt_picks[key][seed] = (fnum(r["test_at_best_val"]), fnum(r["lr"]), bv)

print("\n=== Q2: Adapt test@best-val (mean±std) by mode ===")
print(f"{'cell':32s} {'direction':22s} {'mode':12s} {'repro':>14s} {'paper':>14s} {'delta':>8s}  best_adapt_LRs")

# Re-organize for pretty per-direction head_only vs tuple_head side-by-side
per_dir = defaultdict(dict)
for key, seedmap in adapt_picks.items():
    ds, sb, src, dst, mode = key
    tests = [v[0] * 100 for v in seedmap.values()]
    lrs = [f"{s}:{seedmap[s][1]:g}" for s in seedmap]
    if len(tests) < 1:
        continue
    m = stats.mean(tests)
    sd = stats.pstdev(tests) if len(tests) > 1 else 0.0
    per_dir[(ds, sb, src, dst)][mode] = (m, sd, lrs)

for (ds, sb, src, dst), modes in sorted(per_dir.items()):
    paper_m, paper_s = PAPER_TRANSFER[(ds, sb, src, dst)]
    for mode in ("head_only", "tuple_head"):
        if mode not in modes:
            continue
        m, sd, lrs = modes[mode]
        delta = m - paper_m
        print(f"{ds+'/'+sb:32s} {src+'->'+dst:22s} {mode:12s} {m:6.2f}±{sd:4.2f}  {paper_m:6.2f}±{paper_s:4.2f}  {delta:+7.2f}  {lrs}")

# ----- Q3 LR winners histogram for pretrain -----
print("\n=== Q3: Pretrain LR winners (per cell,task — across 3 seeds) ===")
from collections import Counter
for (ds, sb, task), lrs in sorted(lr_winners.items()):
    c = Counter(lrs)
    print(f"{ds+'/'+sb:32s} {task:10s} {dict(c)}")

# Bonus: adapt LR winners (from tuple_head mode, the mode we care about)
print("\n=== Q3b: Adapt LR winners (tuple_head mode) ===")
adapt_lr_winners = defaultdict(list)
for (ds, sb, src, dst, mode), seedmap in adapt_picks.items():
    if mode != "tuple_head":
        continue
    for seed, (test, lr, bv) in seedmap.items():
        adapt_lr_winners[(ds, sb, src, dst)].append(lr)
for k, lrs in sorted(adapt_lr_winners.items()):
    c = Counter(lrs)
    print(f"{'/'.join(k[:2]):32s} {k[2]+'->'+k[3]:22s} {dict(c)}")
