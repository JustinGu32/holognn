"""Summarize Phase 3 PEARL transfer results.

Separate tables for GCN and GIN processors. For each cell and direction,
show mean+-std at each (M, k), plus the pe.py-default reference row and
the Phase 2 raw-random / one-hot / paper reference columns.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SUMMARY = HERE / "phase3_pearl_transfer" / "summary.csv"

M_VALUES = [10, 20, 50, 100, 200]
K_VALUES = [16, 64]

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


def load():
    with open(SUMMARY) as f:
        return list(csv.DictReader(f))


def pretrain_of(row):
    p = row["pretrain"]
    if p == "scratch":
        return "scratch"
    if p.endswith("_node_pred"):
        return "node_pred"
    if p.endswith("_link_pred"):
        return "link_pred"
    return p


def cell(rows, dataset, sb, proc, n_layers, hidden, M, k, pretrain, target, tag=None):
    by_lr = defaultdict(dict)
    for r in rows:
        if r["dataset"] != dataset or r["sb"] != sb:
            continue
        if r["processor_type"] != proc:
            continue
        if int(r["n_layers"]) != n_layers or int(r["hidden_dim"]) != hidden:
            continue
        if int(r["M"]) != M or int(r["k"]) != k:
            continue
        if tag is not None and r.get("tag") != tag:
            continue
        if pretrain_of(r) != pretrain:
            continue
        if r["task"] != target:
            continue
        if r["test_at_best_val"] in ("", None):
            continue
        lr = float(r["lr"])
        seed = int(r["seed"])
        val = float(r["best_val"]) if r["best_val"] not in ("", None) else float("-inf")
        test = float(r["test_at_best_val"])
        by_lr[lr][seed] = (val, test)
    if not by_lr:
        return None, None, 0
    best_lr, best_val = None, float("-inf")
    for lr, seeds in by_lr.items():
        vals = [v for (v, _t) in seeds.values()]
        mean_val = sum(vals) / len(vals)
        if mean_val > best_val:
            best_val = mean_val
            best_lr = lr
    tests = [t for (_v, t) in by_lr[best_lr].values()]
    mean = sum(tests) / len(tests)
    std = math.sqrt(sum((t - mean) ** 2 for t in tests) / max(len(tests) - 1, 1))
    return mean, std, len(tests)


def fmt(mean, std, n):
    if mean is None:
        return "     -       "
    return f"{mean * 100:5.1f}+-{std * 100:3.1f}"


def main():
    rows = load()
    print(f"Loaded {len(rows)} rows from {SUMMARY}\n")

    for proc in ["gcn", "gin"]:
        print(f"================ PROCESSOR = {proc.upper()} ================\n")
        for (dataset, sb) in [("cora", "power_method"), ("citeseer", "gnn")]:
            variant = "HoloGNN (MP)" if sb == "power_method" else "HoloGNN (GNN)"
            print(f"====== {dataset.upper()} / {variant} ======")
            for row_task in ["node_pred", "link_pred"]:
                for col_task in ["node_pred", "link_pred"]:
                    pretrain_sel = "scratch" if row_task == col_task else row_task
                    tag = f"{row_task} -> {col_task}"
                    ref = REF_ONEHOT.get((dataset, sb, row_task, col_task))
                    paper = REF_PAPER.get((dataset, sb, row_task, col_task))
                    ref_str = f"one-hot {ref[0]:.1f}+-{ref[1]:.1f}" if ref else ""
                    paper_str = f"paper {paper[0]:.1f}+-{paper[1]:.1f}" if paper else ""
                    print(f"\n  [{tag}]   {ref_str}   {paper_str}")

                    # Main grid: L=4, H=64
                    header = f"    Main (L=4, H=64)   " + "".join(f" k={k:<11}" for k in K_VALUES)
                    print(header)
                    for M in M_VALUES:
                        line = f"      M={M:<4}           "
                        for k in K_VALUES:
                            m, s, n = cell(rows, dataset, sb, proc, 4, 64, M, k, pretrain_sel, col_task)
                            line += f" {fmt(m, s, n):<13}"
                        print(line)

                    # pe.py default reference row
                    m, s, n = cell(rows, dataset, sb, proc, 3, 64, 20, 16, pretrain_sel, col_task, tag="pepy_default")
                    ref_line = f"    pe.py (L=3, H=64, M=20, k=16):  {fmt(m, s, n)}"
                    print(ref_line)
            print()


if __name__ == "__main__":
    main()
