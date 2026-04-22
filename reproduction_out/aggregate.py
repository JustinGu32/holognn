"""Aggregate summary.csv into Table 4 format.

Selection rule (from REPRODUCTION.md): for each
(dataset, pre-train task, target task, model, seed), pick the LR with the best
val metric; then report test mean +/- std over 3 seeds.

Table 4 layout (per dataset):
    rows    = pre-train task in {node_pred, link_pred}
    columns = target task in {Node Class., Link Pred.}
    values  = mean +/- std of test_at_best_val across 3 seeds (after LR selection)
    models  = {HoloGNN (MP), HoloGNN (GNN), GCN baseline}
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent
SUMMARY = OUT / "summary.csv"

DATASETS = ["cora", "citeseer", "pubmed"]
MODEL_LABELS = {
    ("holo", "power_method"): "HoloGNN (MP)",
    ("holo", "gnn"): "HoloGNN (GNN)",
    ("gcn", "na"): "GCN (baseline)",
}
PRETRAINS = ["node_pred", "link_pred"]
TARGETS = ["node_pred", "link_pred"]

# Paper Table 4 values (mean, std) for comparison.
# Keys: (dataset, pretrain_task, target_task, model_key) -> (mean_pct, std_pct)
# Node Class. values are accuracy (%), Link Pred. values are AUROC (%).
PAPER_T4 = {
    # CORA, pretrain=node_pred
    ("cora", "node_pred", "node_pred", ("gcn", "na")): (81.4, 1.0),
    ("cora", "node_pred", "link_pred", ("gcn", "na")): (89.9, 0.2),
    ("cora", "node_pred", "node_pred", ("holo", "power_method")): (81.5, 0.8),
    ("cora", "node_pred", "link_pred", ("holo", "power_method")): (91.0, 0.3),
    ("cora", "node_pred", "node_pred", ("holo", "gnn")): (81.6, 0.7),
    ("cora", "node_pred", "link_pred", ("holo", "gnn")): (91.1, 0.4),
    # CORA, pretrain=link_pred
    ("cora", "link_pred", "node_pred", ("gcn", "na")): (74.2, 0.2),
    ("cora", "link_pred", "link_pred", ("gcn", "na")): (89.6, 0.5),
    ("cora", "link_pred", "node_pred", ("holo", "power_method")): (80.5, 0.8),
    ("cora", "link_pred", "link_pred", ("holo", "power_method")): (92.5, 0.5),
    ("cora", "link_pred", "node_pred", ("holo", "gnn")): (80.2, 0.5),
    ("cora", "link_pred", "link_pred", ("holo", "gnn")): (93.9, 0.1),
    # CITESEER, pretrain=node_pred
    ("citeseer", "node_pred", "node_pred", ("gcn", "na")): (70.1, 0.7),
    ("citeseer", "node_pred", "link_pred", ("gcn", "na")): (89.5, 0.8),
    ("citeseer", "node_pred", "node_pred", ("holo", "power_method")): (70.0, 0.2),
    ("citeseer", "node_pred", "link_pred", ("holo", "power_method")): (93.7, 0.1),
    ("citeseer", "node_pred", "node_pred", ("holo", "gnn")): (70.1, 0.8),
    ("citeseer", "node_pred", "link_pred", ("holo", "gnn")): (94.0, 0.6),
    # CITESEER, pretrain=link_pred
    ("citeseer", "link_pred", "node_pred", ("gcn", "na")): (68.3, 0.2),
    ("citeseer", "link_pred", "link_pred", ("gcn", "na")): (91.4, 0.2),
    ("citeseer", "link_pred", "node_pred", ("holo", "power_method")): (69.0, 0.8),
    ("citeseer", "link_pred", "link_pred", ("holo", "power_method")): (94.9, 0.5),
    ("citeseer", "link_pred", "node_pred", ("holo", "gnn")): (69.0, 0.9),
    ("citeseer", "link_pred", "link_pred", ("holo", "gnn")): (95.0, 0.5),
    # PUBMED, pretrain=node_pred
    ("pubmed", "node_pred", "node_pred", ("gcn", "na")): (79.0, 0.2),
    ("pubmed", "node_pred", "link_pred", ("gcn", "na")): (93.2, 0.1),
    ("pubmed", "node_pred", "node_pred", ("holo", "power_method")): (78.7, 0.2),
    ("pubmed", "node_pred", "link_pred", ("holo", "power_method")): (93.5, 0.2),
    ("pubmed", "node_pred", "node_pred", ("holo", "gnn")): (78.7, 0.8),
    ("pubmed", "node_pred", "link_pred", ("holo", "gnn")): (93.8, 0.1),
    # PUBMED, pretrain=link_pred
    ("pubmed", "link_pred", "node_pred", ("gcn", "na")): (76.8, 0.1),
    ("pubmed", "link_pred", "link_pred", ("gcn", "na")): (96.0, 0.7),
    ("pubmed", "link_pred", "node_pred", ("holo", "power_method")): (79.7, 0.4),
    ("pubmed", "link_pred", "link_pred", ("holo", "power_method")): (96.7, 0.4),
    ("pubmed", "link_pred", "node_pred", ("holo", "gnn")): (79.8, 0.5),
    ("pubmed", "link_pred", "link_pred", ("holo", "gnn")): (97.2, 0.8),
}


def load_rows():
    with open(SUMMARY) as f:
        return list(csv.DictReader(f))


def pretrain_of(row):
    """node_pred/link_pred/scratch -> source task for this run."""
    # "pretrain" field is "scratch" when trained from scratch, else the stem
    # of the ckpt (e.g. "cora_holo-..._node_pred"). Extract the source task.
    p = row["pretrain"]
    if p == "scratch":
        return "scratch"
    if p.endswith("_node_pred"):
        return "node_pred"
    if p.endswith("_link_pred"):
        return "link_pred"
    return p


def cell(rows, dataset, model_key, pretrain, target):
    """Given a filtered set of rows, pick best LR per seed then mean/std over seeds."""
    per_seed_best = {}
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
        seed = int(r["seed"])
        best_val = float(r["best_val"]) if r["best_val"] not in ("", None) else float("-inf")
        test_val = float(r["test_at_best_val"])
        prev = per_seed_best.get(seed)
        if prev is None or best_val > prev[0]:
            per_seed_best[seed] = (best_val, test_val, float(r["lr"]))
    if len(per_seed_best) == 0:
        return None, None, 0
    tests = [v[1] for v in per_seed_best.values()]
    mean = sum(tests) / len(tests)
    if len(tests) > 1:
        std = math.sqrt(sum((t - mean) ** 2 for t in tests) / (len(tests) - 1))
    else:
        std = 0.0
    return mean, std, len(per_seed_best)


def fmt(mean, std, n):
    if mean is None:
        return "    -          "
    return f"{mean * 100:5.1f}+/-{std * 100:3.1f} (n={n})"


def fmt_paper(dataset, pretrain, target, model_key):
    paper = PAPER_T4.get((dataset, pretrain, target, model_key))
    if paper is None:
        return "     -      "
    m, s = paper
    return f"paper {m:5.1f}+/-{s:3.1f}"


def main():
    rows = load_rows()
    print(f"Loaded {len(rows)} run rows from {SUMMARY}")

    for dataset in DATASETS:
        print(f"\n=== {dataset.upper()} ===")
        header_label = "pretrain -> target"
        header = f"  {header_label:<22}" + "".join(f" {t:<32}" for t in TARGETS)
        for model_key, model_name in MODEL_LABELS.items():
            print(f"\n  [{model_name}]")
            print(header)
            # Diagonal: "from-scratch" + target=task gives pretrain==target==that task.
            # Off-diagonal: adapt run: pretrain=row_task ckpt -> target=column_task.
            for row_task in PRETRAINS:
                line = f"  {row_task:<22}"
                for col_task in TARGETS:
                    if row_task == col_task:
                        mean, std, n = cell(rows, dataset, model_key, "scratch", col_task)
                    else:
                        mean, std, n = cell(rows, dataset, model_key, row_task, col_task)
                    paper_str = fmt_paper(dataset, row_task, col_task, model_key)
                    line += f" {fmt(mean, std, n):<16} {paper_str:<15}"
                print(line)

    print()
    # Also print a coverage summary: how many runs in each (dataset,model) cell
    print("=== COVERAGE ===")
    counts = defaultdict(int)
    for r in rows:
        counts[(r["dataset"], r["model"], r["sb"])] += 1
    for (ds, m, sb), c in sorted(counts.items()):
        print(f"  {ds:<10} {m}-{sb:<14} {c:>4} / 24 runs (expected)")


if __name__ == "__main__":
    main()
