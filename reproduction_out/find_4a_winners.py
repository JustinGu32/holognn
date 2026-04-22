"""For each (cell, task, direction), pick the best-val 4A_sparse_perpass configuration
   (over M, k, lr, seed) and report test@best-val stats against the Phase 5 baseline.

   This tells us if 4A still beats paper-matched baseline on the cells where it won before.
"""
import csv
from collections import defaultdict
from pathlib import Path
import statistics as stats
import re

P4 = Path("/lfs/ampere7/0/justingu/tmp/holognn/reproduction_out/phase4_variants/summary.csv")

rows = []
with P4.open() as f:
    r = csv.DictReader(f)
    for row in r:
        if row["variant"] != "4A_sparse_perpass":
            continue
        rows.append(row)

# Identify direction: if pretrain=="scratch" -> from-scratch on task; else from=<other>_to-task
def src_task(row):
    p = row["pretrain"]
    if p == "scratch":
        return "scratch"
    # pretrain label encodes task at end: ..._node_pred or ..._link_pred
    if p.endswith("_node_pred"):
        return "node_pred"
    if p.endswith("_link_pred"):
        return "link_pred"
    return "unknown"

# Group by (ds, sb, src, dst), pick per-seed the config with max best_val, then aggregate.
def fnum(x):
    try:
        return float(x)
    except Exception:
        return None

picks = defaultdict(dict)  # key -> seed -> (test, best_val, M, k, lr)
for row in rows:
    ds = row["dataset"]
    sb = row["sb"]
    dst = row["task"]
    src = src_task(row)
    seed = row["seed"]
    bv = fnum(row["best_val"])
    tv = fnum(row["test_at_best_val"])
    if bv is None:
        continue
    key = (ds, sb, src, dst)
    cur = picks[key].get(seed)
    if cur is None or bv > cur[1]:
        picks[key][seed] = (tv, bv, row["M"], row["k"], row["lr"])

# Paper reference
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
PAPER_SCRATCH = {
    ("cora", "power_method", "node_pred"):  (84.1, 0.5),
    ("cora", "power_method", "link_pred"):  (92.5, 0.5),
    ("cora", "gnn",          "node_pred"):  (85.2, 0.4),
    ("cora", "gnn",          "link_pred"):  (93.9, 0.1),
    ("citeseer", "power_method", "node_pred"): (71.2, 0.9),
    ("citeseer", "power_method", "link_pred"): (94.9, 0.5),
    ("citeseer", "gnn",          "node_pred"): (72.5, 0.6),
    ("citeseer", "gnn",          "link_pred"): (95.0, 0.5),
}

print("=== 4A best config by val per (cell, src->dst) ===")
print(f"{'cell':28s} {'direction':22s} {'4A test (mean±std)':>20s} {'paper':>16s} {'delta':>8s}  best_configs_per_seed")
for key, seedmap in sorted(picks.items()):
    ds, sb, src, dst = key
    tests = [v[0] * 100 for v in seedmap.values()]
    if not tests:
        continue
    m = stats.mean(tests)
    sd = stats.pstdev(tests) if len(tests) > 1 else 0.0
    if src == "scratch":
        p_m, p_s = PAPER_SCRATCH.get((ds, sb, dst), (None, None))
    else:
        p_m, p_s = PAPER_TRANSFER.get((ds, sb, src, dst), (None, None))
    if p_m is None:
        continue
    delta = m - p_m
    cfgs = [f"{s}:M={v[2]},k={v[3]},lr={v[4]}" for s, v in seedmap.items()]
    print(f"{ds+'/'+sb:28s} {src+'->'+dst:22s} {m:6.2f}±{sd:4.2f}   {p_m:6.2f}±{p_s:4.2f}  {delta:+7.2f}  {cfgs}")
