"""Side-by-side: random-breakings vs one-hot reproduction vs paper Table 4.

Reads the holo rows from both summary.csv files and prints a cell-by-cell
comparison for each (dataset, pretrain, target, model).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).parent
ONEHOT_CSV = HERE / "summary.csv"
RANDOM_CSV = HERE / "random_breakings" / "summary.csv"

# Reuse paper values + helpers from aggregate.py.
import sys
sys.path.insert(0, str(HERE))
from aggregate import PAPER_T4, pretrain_of, cell, MODEL_LABELS  # noqa: E402

DATASETS = ["cora", "citeseer", "pubmed"]
HOLO_MODELS = [
    (("holo", "power_method"), "HoloGNN (MP)"),
    (("holo", "gnn"), "HoloGNN (GNN)"),
]


def load(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fmt_pair(mean, std, n):
    if mean is None:
        return "     -      "
    return f"{mean * 100:5.1f}+-{std * 100:3.1f}"


def main():
    onehot = load(ONEHOT_CSV)
    rand = load(RANDOM_CSV)
    print(f"one-hot rows: {len(onehot)}    random rows: {len(rand)}")

    for dataset in DATASETS:
        print(f"\n=== {dataset.upper()} ===")
        for model_key, model_name in HOLO_MODELS:
            print(f"\n  [{model_name}]")
            print(f"  {'pretrain -> target':<22}  {'random':<14} {'one-hot':<14} {'paper':<14}")
            for row_task in ["node_pred", "link_pred"]:
                for col_task in ["node_pred", "link_pred"]:
                    pretrain_sel = "scratch" if row_task == col_task else row_task
                    r_m, r_s, r_n = cell(rand, dataset, model_key, pretrain_sel, col_task)
                    o_m, o_s, o_n = cell(onehot, dataset, model_key, pretrain_sel, col_task)
                    p = PAPER_T4.get((dataset, row_task, col_task, model_key))
                    p_str = f"{p[0]:5.1f}+-{p[1]:3.1f}" if p else "     -      "
                    tag = f"{row_task} -> {col_task}"
                    delta = ""
                    if r_m is not None and o_m is not None:
                        delta = f"  (Δ={100 * (r_m - o_m):+.1f})"
                    print(
                        f"  {tag:<22}  {fmt_pair(r_m, r_s, r_n):<14} "
                        f"{fmt_pair(o_m, o_s, o_n):<14} {p_str:<14}{delta}"
                    )


if __name__ == "__main__":
    main()
