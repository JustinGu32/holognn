"""Paper-faithful aggregation.

Rule (Appendix E.2): "report the test for the configuration achieving the best
validation metric. Each experiment is repeated for 3 different seeds."

Interpretation: for each (dataset, pretrain, target, model), pick *one* LR by
best *mean* validation metric across the 3 seeds, then report test mean+-std
across those same 3 seeds at that fixed LR.

Differs from aggregate.py which picks best LR *per seed independently*. The
per-seed rule is more permissive and gives optimistic means / low stds.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from aggregate import PAPER_T4, pretrain_of, MODEL_LABELS, DATASETS  # noqa: E402


def load_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def cell_paper(rows, dataset, model_key, pretrain, target):
    """Paper-faithful selection: one LR per (dataset, model, pretrain, target),
    chosen by mean val across seeds; then mean+-std of test over those seeds."""
    by_lr_seed = defaultdict(dict)  # {lr: {seed: (val, test)}}
    for r in rows:
        if r["dataset"] != dataset:
            continue
        if (r["model"], r["sb"]) != model_key:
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
        by_lr_seed[lr][seed] = (val, test)

    if not by_lr_seed:
        return None, None, 0, None

    # Pick the LR with best mean val over all seeds (must have data for each seed).
    best_lr, best_val_mean = None, float("-inf")
    for lr, seed_map in by_lr_seed.items():
        vals = [v for (v, _t) in seed_map.values()]
        mean_val = sum(vals) / len(vals)
        if mean_val > best_val_mean:
            best_val_mean = mean_val
            best_lr = lr

    tests = [t for (_v, t) in by_lr_seed[best_lr].values()]
    mean = sum(tests) / len(tests)
    std = math.sqrt(sum((t - mean) ** 2 for t in tests) / max(len(tests) - 1, 1))
    return mean, std, len(tests), best_lr


def fmt(mean, std, n):
    if mean is None:
        return "    -          "
    return f"{mean * 100:5.1f}+-{std * 100:3.1f} (n={n})"


def main():
    summary_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "summary.csv"
    rows = load_rows(summary_path)
    print(f"Loaded {len(rows)} rows from {summary_path}")
    print("Selection rule: one LR per cell (best mean val across seeds), then mean+-std of test across 3 seeds.")

    for dataset in DATASETS:
        print(f"\n=== {dataset.upper()} ===")
        for model_key, model_name in MODEL_LABELS.items():
            print(f"\n  [{model_name}]")
            print(f"  {'pretrain -> target':<22} {'paper-faithful':<18} {'paper':<14} lr")
            for row_task in ["node_pred", "link_pred"]:
                for col_task in ["node_pred", "link_pred"]:
                    pretrain = "scratch" if row_task == col_task else row_task
                    m, s, n, lr = cell_paper(rows, dataset, model_key, pretrain, col_task)
                    p = PAPER_T4.get((dataset, row_task, col_task, model_key))
                    p_str = f"{p[0]:5.1f}+-{p[1]:3.1f}" if p else "     -      "
                    lr_str = f"lr={lr}" if lr is not None else ""
                    print(
                        f"  {row_task} -> {col_task:<12} "
                        f"{fmt(m, s, n):<18} {p_str:<14} {lr_str}"
                    )


if __name__ == "__main__":
    main()
