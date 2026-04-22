"""Summarize phase2_mk_transfer/summary.csv.

For each (dataset, sb) cell, show a (M, k) heatmap for each of the four
(pretrain, target) pairs, with paper + my one-hot reproduction as reference.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SUMMARY = HERE / "phase2_mk_transfer" / "summary.csv"

M_VALUES = [10, 20, 50, 100, 200]
K_VALUES = [1, 4, 16, 64]

# Reference values: (my one-hot reproduction mean, my one-hot std) and (paper mean, paper std)
REF_ONEHOT = {
    # (dataset, sb, row_task, col_task)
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


def cell(rows, dataset, sb, M, k, pretrain, target):
    by_lr = defaultdict(dict)
    for r in rows:
        if r["dataset"] != dataset or r["sb"] != sb:
            continue
        if int(r["M"]) != M or int(r["k"]) != k:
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


def main():
    rows = load()
    print(f"Loaded {len(rows)} rows from {SUMMARY}\n")

    for (dataset, sb) in [("cora", "power_method"), ("citeseer", "gnn")]:
        variant = "HoloGNN (MP)" if sb == "power_method" else "HoloGNN (GNN)"
        print(f"========== {dataset.upper()} / {variant} ==========")
        for row_task in ["node_pred", "link_pred"]:
            for col_task in ["node_pred", "link_pred"]:
                pretrain_sel = "scratch" if row_task == col_task else row_task
                tag = f"{row_task} -> {col_task}"
                ref = REF_ONEHOT.get((dataset, sb, row_task, col_task))
                paper = REF_PAPER.get((dataset, sb, row_task, col_task))
                ref_str = f"one-hot {ref[0]:.1f}+-{ref[1]:.1f}" if ref else ""
                paper_str = f"paper {paper[0]:.1f}+-{paper[1]:.1f}" if paper else ""
                print(f"\n  [{tag}]   {ref_str}   {paper_str}")
                header = f"      {'':<6}" + "".join(f" k={k:<13}" for k in K_VALUES)
                print(header)
                for M in M_VALUES:
                    line = f"    M={M:<4}"
                    for k in K_VALUES:
                        m, s, n = cell(rows, dataset, sb, M, k, pretrain_sel, col_task)
                        if m is None:
                            cell_str = "    -       "
                        else:
                            cell_str = f"{m * 100:4.1f}+-{s * 100:3.1f}"
                        line += f" {cell_str:<15}"
                    print(line)
        print()


if __name__ == "__main__":
    main()
