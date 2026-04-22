"""4A under Phase 5 head_only protocol — head-to-head vs Phase 5 baseline."""
import csv
import re
import statistics as stats
from collections import defaultdict
from pathlib import Path

P5B = Path("/lfs/ampere7/0/justingu/tmp/holognn/reproduction_out/phase5b_sweep/summary.csv")

# Phase 5 head_only baseline (from analyze_phase5.py output)
P5_BASELINE = {
    ("cora", "power_method", "link_pred", "node_pred"): (80.57, 1.43),
    ("cora", "power_method", "node_pred", "link_pred"): (91.23, 0.76),
    ("citeseer", "gnn",      "link_pred", "node_pred"): (69.27, 0.98),
    ("citeseer", "gnn",      "node_pred", "link_pred"): (92.44, 1.09),
}
# scratch baselines (best-val pretrain from Phase 5)
P5_SCRATCH = {
    ("cora", "power_method", "node_pred"): (81.17, 1.11),
    ("cora", "power_method", "link_pred"): (92.98, 0.06),
    ("citeseer", "gnn",      "node_pred"): (67.10, 0.29),
    ("citeseer", "gnn",      "link_pred"): (95.03, 0.94),
}
PAPER_TRANSFER = {
    ("cora", "power_method", "link_pred", "node_pred"): (80.5, 0.8),
    ("cora", "power_method", "node_pred", "link_pred"): (91.0, 0.8),
    ("citeseer", "gnn",      "link_pred", "node_pred"): (69.0, 0.9),
    ("citeseer", "gnn",      "node_pred", "link_pred"): (92.2, 1.7),
}
PAPER_SCRATCH = {
    ("cora", "power_method", "node_pred"): (84.1, 0.5),
    ("cora", "power_method", "link_pred"): (92.5, 0.5),
    ("citeseer", "gnn",      "node_pred"): (72.5, 0.6),
    ("citeseer", "gnn",      "link_pred"): (95.0, 0.5),
}


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


rows = list(csv.DictReader(P5B.open()))
pretrain = [r for r in rows if r["stage"] == "pretrain"]
adapt = [r for r in rows if r["stage"] == "adapt"]

print(f"pretrain rows: {len(pretrain)}  adapt rows: {len(adapt)}")

# --- Pretrain (scratch) best-val per (ds, sb, task, seed) ---
print("\n=== 4A pretrain (scratch) vs Phase 5 baseline vs paper ===")
best_pre = {}
for r in pretrain:
    key = (r["dataset"], r["sb"], r["task"], r["seed"])
    bv = fnum(r["best_val"])
    if bv is None:
        continue
    cur = best_pre.get(key)
    if cur is None or bv > fnum(cur["best_val"]):
        best_pre[key] = r

by_cell = defaultdict(list)
for key, r in best_pre.items():
    ds, sb, task, seed = key
    by_cell[(ds, sb, task)].append((seed, fnum(r["test_at_best_val"]), fnum(r["lr"])))

print(f"{'cell':28s} {'task':10s} {'4A test':>14s} {'P5 baseline':>14s} {'paper':>14s} {'4A-P5':>8s} {'4A-paper':>9s}")
for (ds, sb, task), seeds in sorted(by_cell.items()):
    tests = [s[1] * 100 for s in seeds]
    m = stats.mean(tests)
    sd = stats.pstdev(tests) if len(tests) > 1 else 0.0
    p5_m, p5_s = P5_SCRATCH[(ds, sb, task)]
    paper_m, paper_s = PAPER_SCRATCH[(ds, sb, task)]
    lrs = [f"{s[0]}:{s[2]:g}" for s in seeds]
    print(f"{ds+'/'+sb:28s} {task:10s} {m:6.2f}±{sd:4.2f}  {p5_m:6.2f}±{p5_s:4.2f}  {paper_m:6.2f}±{paper_s:4.2f}  {m-p5_m:+7.2f}  {m-paper_m:+8.2f}  lrs={lrs}")

# --- Adapt head_only best-val per (ds, sb, src, dst, seed) ---
print("\n=== 4A adapt head_only vs Phase 5 baseline vs paper ===")
def extract_src(lab):
    m = re.search(r"from-([^_]+_[^_]+)_to-", lab)
    return m.group(1) if m else None

picks = defaultdict(dict)
for r in adapt:
    src = extract_src(r["label"])
    dst = r["task"]
    bv = fnum(r["best_val"])
    if bv is None:
        continue
    key = (r["dataset"], r["sb"], src, dst)
    seed = r["seed"]
    cur = picks[key].get(seed)
    if cur is None or bv > cur[2]:
        picks[key][seed] = (fnum(r["test_at_best_val"]), fnum(r["lr"]), bv)

print(f"{'cell':28s} {'direction':22s} {'4A test':>14s} {'P5 baseline':>14s} {'paper':>14s} {'4A-P5':>8s} {'4A-paper':>9s}")
for key, seedmap in sorted(picks.items()):
    ds, sb, src, dst = key
    tests = [v[0] * 100 for v in seedmap.values()]
    m = stats.mean(tests)
    sd = stats.pstdev(tests) if len(tests) > 1 else 0.0
    p5_m, p5_s = P5_BASELINE[(ds, sb, src, dst)]
    paper_m, paper_s = PAPER_TRANSFER[(ds, sb, src, dst)]
    lrs = [f"{s}:{seedmap[s][1]:g}" for s in seedmap]
    print(f"{ds+'/'+sb:28s} {src+'->'+dst:22s} {m:6.2f}±{sd:4.2f}  {p5_m:6.2f}±{p5_s:4.2f}  {paper_m:6.2f}±{paper_s:4.2f}  {m-p5_m:+7.2f}  {m-paper_m:+8.2f}  lrs={lrs}")
