"""Summarize phase1_mk/summary.csv as a (M, k) heatmap.

For each (M, k), pick best LR by mean val across 3 seeds (paper-faithful rule),
then report test mean±std at that LR.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SUMMARY = HERE / "phase1_mk" / "summary.csv"

M_VALUES = [10, 20, 50, 100, 200]
K_VALUES = [1, 4, 16, 64]


def load():
    with open(SUMMARY) as f:
        return list(csv.DictReader(f))


def cell(rows, m, k):
    by_lr = defaultdict(dict)  # {lr: {seed: (val, test)}}
    for r in rows:
        if int(r["M"]) != m or int(r["k"]) != k:
            continue
        if r["test_at_best_val"] in ("", None):
            continue
        lr = float(r["lr"])
        seed = int(r["seed"])
        val = float(r["best_val"]) if r["best_val"] not in ("", None) else float("-inf")
        test = float(r["test_at_best_val"])
        by_lr[lr][seed] = (val, test)

    if not by_lr:
        return None, None, 0, None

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
    return mean, std, len(tests), best_lr


def main():
    rows = load()
    print(f"Loaded {len(rows)} rows from {SUMMARY}")
    print()
    print("Cora HoloGNN (MP), node_pred from scratch — test accuracy (%).")
    print("Cells: mean+-std (n=3) [lr]. One-hot baseline (M=8, k=1): 81.5 +- 1.2")
    print()

    header = f"  {'':<6} " + "".join(f" k={k:<15}" for k in K_VALUES)
    print(header)
    for m in M_VALUES:
        line = f"  M={m:<4} "
        for k in K_VALUES:
            mean, std, n, lr = cell(rows, m, k)
            if mean is None:
                line += f" {'—':<17}"
            else:
                line += f" {mean * 100:4.1f}+-{std * 100:3.1f}  [lr={lr}] "
        print(line)


if __name__ == "__main__":
    main()
