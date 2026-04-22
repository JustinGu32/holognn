"""Summarize Phase 4 variants + cross-phase comparison.

For each (cell × direction), produce one table with columns for every variant at
matching (M, k):
  one-hot     (Phase 0 fixed baseline, ref only)
  paper       (Bevilacqua et al. Table 4, ref only)
  dense-pp    (Phase 2: dense random, per-pass)
  dense-pp+P  (Phase 3: dense random, per-pass, PEARL-GCN — pe.py default only)
  4A sparse-pp
  4B1 dense-frozen
  4B2 dense-frozen+P
  4C sparse-frozen

Aggregated with paper-faithful LR-selection: for each (variant, cell, direction,
M, k), pick the LR with the highest mean best_val across seeds, then report
mean±std of test_at_best_val at that LR.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
P4_SUMMARY = HERE / "phase4_variants" / "summary.csv"
P3_SUMMARY = HERE / "phase3_pearl_transfer" / "summary.csv"
P2_SUMMARY = HERE / "phase2_mk_transfer" / "summary.csv"

M_VALUES = [10, 20, 50, 100]
K_VALUES = [1, 4, 16, 64]

REF_ONEHOT = {
    ("cora", "power_method", "node_pred", "node_pred"): (81.5, 1.2),
    ("cora", "power_method", "node_pred", "link_pred"): (91.9, 0.3),
    ("cora", "power_method", "link_pred", "node_pred"): (77.5, 1.7),
    ("cora", "power_method", "link_pred", "link_pred"): (90.5, 0.8),
    ("citeseer", "gnn", "node_pred", "node_pred"): (67.0, 1.8),
    ("citeseer", "gnn", "node_pred", "link_pred"): (93.0, 0.4),
    ("citeseer", "gnn", "link_pred", "node_pred"): (59.1, 3.5),
    ("citeseer", "gnn", "link_pred", "link_pred"): (89.9, 0.8),
}
REF_PAPER = {
    ("cora", "power_method", "node_pred", "node_pred"): (81.5, 0.8),
    ("cora", "power_method", "node_pred", "link_pred"): (91.0, 0.3),
    ("cora", "power_method", "link_pred", "node_pred"): (80.5, 0.8),
    ("cora", "power_method", "link_pred", "link_pred"): (92.5, 0.5),
    ("citeseer", "gnn", "node_pred", "node_pred"): (70.1, 0.8),
    ("citeseer", "gnn", "node_pred", "link_pred"): (94.0, 0.6),
    ("citeseer", "gnn", "link_pred", "node_pred"): (69.0, 0.9),
    ("citeseer", "gnn", "link_pred", "link_pred"): (95.0, 0.5),
}


def pretrain_of(p):
    if p == "scratch":
        return "scratch"
    if p.endswith("_node_pred"):
        return "node_pred"
    if p.endswith("_link_pred"):
        return "link_pred"
    return p


def load(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def best_lr_cell(rows):
    """Given an iterable of rows at a fixed (variant,cell,dir,M,k), return
    (mean, std, n) after selecting the LR with the highest mean best_val."""
    by_lr = defaultdict(dict)
    for r in rows:
        if r.get("test_at_best_val") in (None, ""):
            continue
        lr = float(r["lr"])
        seed = int(r["seed"])
        val = float(r["best_val"]) if r.get("best_val") not in (None, "") else float("-inf")
        test = float(r["test_at_best_val"])
        by_lr[lr][seed] = (val, test)
    if not by_lr:
        return None, None, 0
    best_lr, best_val = None, float("-inf")
    for lr, seeds in by_lr.items():
        vals = [v for (v, _t) in seeds.values()]
        mv = sum(vals) / len(vals)
        if mv > best_val:
            best_val, best_lr = mv, lr
    tests = [t for (_v, t) in by_lr[best_lr].values()]
    mean = sum(tests) / len(tests)
    std = math.sqrt(sum((t - mean) ** 2 for t in tests) / max(len(tests) - 1, 1))
    return mean * 100, std * 100, len(tests)


def fmt(mean, std, n):
    if mean is None:
        return "   -   "
    return f"{mean:5.1f}±{std:4.1f}"


def filter_rows(rows, pred):
    return [r for r in rows if pred(r)]


def cell_p4(p4_rows, variant, dataset, sb, M, k, pretrain, target):
    return best_lr_cell(filter_rows(p4_rows, lambda r:
        r.get("variant") == variant
        and r["dataset"] == dataset and r["sb"] == sb
        and int(r["M"]) == M and int(r["k"]) == k
        and pretrain_of(r["pretrain"]) == pretrain
        and r["task"] == target
    ))


def cell_p3(p3_rows, dataset, sb, M, k, pretrain, target):
    # Phase 3: pe.py default only (processor_type=gcn, n_layers=3, hidden=64, tag=pepy_default)
    return best_lr_cell(filter_rows(p3_rows, lambda r:
        r["dataset"] == dataset and r["sb"] == sb
        and r.get("tag") == "pepy_default"
        and r.get("processor_type") == "gcn"
        and int(r["M"]) == M and int(r["k"]) == k
        and pretrain_of(r["pretrain"]) == pretrain
        and r["task"] == target
    ))


def cell_p2(p2_rows, dataset, sb, M, k, pretrain, target):
    return best_lr_cell(filter_rows(p2_rows, lambda r:
        r["dataset"] == dataset and r["sb"] == sb
        and int(r["M"]) == M and int(r["k"]) == k
        and pretrain_of(r["pretrain"]) == pretrain
        and r["task"] == target
    ))


def main():
    p4 = load(P4_SUMMARY)
    p3 = load(P3_SUMMARY)
    p2 = load(P2_SUMMARY)
    print(f"Loaded: phase4={len(p4)}, phase3={len(p3)}, phase2={len(p2)}\n")

    for (dataset, sb) in [("cora", "power_method"), ("citeseer", "gnn")]:
        variant_label = "HoloGNN (MP)" if sb == "power_method" else "HoloGNN (GNN)"
        print(f"\n============ {dataset.upper()} / {variant_label} ============")
        for row_task in ["node_pred", "link_pred"]:
            for col_task in ["node_pred", "link_pred"]:
                pre = "scratch" if row_task == col_task else row_task
                direction = f"{row_task} -> {col_task}"
                onehot = REF_ONEHOT.get((dataset, sb, row_task, col_task))
                paper = REF_PAPER.get((dataset, sb, row_task, col_task))
                onehot_s = f"one-hot {onehot[0]:.1f}±{onehot[1]:.1f}" if onehot else ""
                paper_s = f"paper {paper[0]:.1f}±{paper[1]:.1f}" if paper else ""
                print(f"\n  [{direction}]  {onehot_s}  |  {paper_s}")
                header = (
                    f"    {'M':>4} {'k':>3}   "
                    f"{'dense-pp':>10} {'dense-pp+P':>10} "
                    f"{'4A spa-pp':>10} {'4B1 denF':>10} "
                    f"{'4B2 denF+P':>11} {'4C spaF':>10}"
                )
                print(header)
                for M in M_VALUES:
                    for k in K_VALUES:
                        p2_m = cell_p2(p2, dataset, sb, M, k, pre, col_task)
                        p3_m = cell_p3(p3, dataset, sb, M, k, pre, col_task)
                        p4a = cell_p4(p4, "4A_sparse_perpass", dataset, sb, M, k, pre, col_task)
                        p4b1 = cell_p4(p4, "4B1_dense_frozen", dataset, sb, M, k, pre, col_task)
                        p4b2 = cell_p4(p4, "4B2_dense_frozen_pearl", dataset, sb, M, k, pre, col_task)
                        p4c = cell_p4(p4, "4C_sparse_frozen", dataset, sb, M, k, pre, col_task)
                        line = (
                            f"    {M:>4} {k:>3}   "
                            f"{fmt(*p2_m):>10} {fmt(*p3_m):>10} "
                            f"{fmt(*p4a):>10} {fmt(*p4b1):>10} "
                            f"{fmt(*p4b2):>11} {fmt(*p4c):>10}"
                        )
                        print(line)


if __name__ == "__main__":
    main()
