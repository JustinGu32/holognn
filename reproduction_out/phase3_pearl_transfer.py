"""Phase 3 transfer sweep: PEARL-style processor on random breakings.

Two processor backbones (GCN, GIN), each with BN + residual skips inside.
Full 4-run transfer protocol (pretrain node, pretrain link, adapt n->l, adapt l->n)
for each config.

Grid:
  Main (paper REDDIT-like architecture: n_layers=4, hidden_dim=64):
    processor ∈ {gcn, gin}
    M ∈ {10, 20, 50, 100, 200}
    k ∈ {16, 64}
  pe.py reference (lineage with the user's old PEARL code defaults):
    processor ∈ {gcn, gin}
    n_layers=3, hidden_dim=64, M=20, k=16

2 cells × 3 seeds × 2 LRs × 4 runs/combo per (processor, M, k, n_layers, hidden).
Total: 20 (main) + 2 (pe.py ref) = 22 configs × 48 runs = 1056 runs.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from queue import Queue

REPO = Path("/lfs/ampere7/0/justingu/tmp/holognn")
OUT = REPO / "reproduction_out" / "phase3_pearl_transfer"
CKPT = OUT / "checkpoints"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"

for d in [CKPT, LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# (dataset, model, symmetry_breaking_model)
CELLS = [
    ("cora", "holo", "power_method"),
    ("citeseer", "holo", "gnn"),
]
SEEDS = [42, 0, 1]
LRS = [0.01, 0.001]
DEFAULT_GPUS = [1, 4]

# Build the list of (processor_type, n_layers, hidden_dim, M, k) configs.
def build_configs():
    configs = []
    # Main grid: paper REDDIT-like, vary M and k
    for proc in ["gcn", "gin"]:
        for M in [10, 20, 50, 100, 200]:
            for k in [16, 64]:
                configs.append({
                    "processor_type": proc,
                    "n_layers": 4,
                    "hidden_dim": 64,
                    "M": M,
                    "k": k,
                    "tag": "main",
                })
    # pe.py default reference (3 layers, H=64, M=20, k=16)
    for proc in ["gcn", "gin"]:
        configs.append({
            "processor_type": proc,
            "n_layers": 3,
            "hidden_dim": 64,
            "M": 20,
            "k": 16,
            "tag": "pepy_default",
        })
    return configs


def label_for(dataset, sb, cfg, seed, lr, task, pretrain):
    pre = pretrain if pretrain else "scratch"
    return (
        f"p3_{dataset}_{sb}_{cfg['processor_type']}"
        f"_L{cfg['n_layers']}H{cfg['hidden_dim']}"
        f"_M{cfg['M']}_k{cfg['k']}"
        f"_seed{seed}_lr{lr}_{task}_from-{pre}"
    )


def run_one(gpu_id, dataset, model, sb, cfg, seed, lr, task, pretrained_ckpt, label, ckpt_save=None):
    log_file = LOG / f"{label}.log"
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", task,
        "--model", model,
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64",
        "--num_layers", "2",
        "--n_breakings", str(cfg["M"]),
        "--random_breakings",
        "--random_dim", str(cfg["k"]),
        "--pearl_process",
        "--pearl_processor_type", cfg["processor_type"],
        "--pearl_n_layers", str(cfg["n_layers"]),
        "--pearl_hidden_dim", str(cfg["hidden_dim"]),
        "--n_epochs", "500",
        "--lr", str(lr),
        "--seed", str(seed),
    ]
    if task == "node_pred":
        cmd += ["--dropout", "0.5", "--linear_classifier"]
    if pretrained_ckpt is not None:
        cmd += ["--pretrained_path", str(pretrained_ckpt)]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(WANDB_DIR)
    env["WANDB_RUN_ID"] = label

    t0 = time.time()
    with open(log_file, "w") as f:
        f.write(f"# CMD: {' '.join(cmd)}\n")
        f.flush()
        res = subprocess.run(
            cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
        )
    dt = time.time() - t0

    log_text = log_file.read_text()
    tbv = re.findall(r"Test @ Best Val ([\d.]+)", log_text)
    test_at_bv = float(tbv[-1]) if tbv else None
    vals = re.findall(r"Val: ([\d.]+)", log_text)
    best_val = max(float(v) for v in vals) if vals else None

    if res.returncode == 0 and ckpt_save is not None:
        pattern = f"{model}-{task}.pt"
        cands = list(WANDB_DIR.glob(f"**/*{label}*/**/{pattern}"))
        if not cands:
            cands = sorted(
                WANDB_DIR.glob(f"**/{pattern}"),
                key=lambda p: p.stat().st_mtime,
            )[-1:]
        if cands:
            shutil.copy(cands[-1], ckpt_save)

    return {
        "label": label, "dataset": dataset, "model": model, "sb": sb,
        "processor_type": cfg["processor_type"],
        "n_layers": cfg["n_layers"], "hidden_dim": cfg["hidden_dim"],
        "M": cfg["M"], "k": cfg["k"], "tag": cfg["tag"],
        "seed": seed, "lr": lr, "task": task,
        "pretrain": "scratch" if pretrained_ckpt is None else Path(pretrained_ckpt).stem,
        "test_at_best_val": test_at_bv, "best_val": best_val,
        "return_code": res.returncode, "time_sec": round(dt, 1),
    }


def run_combo(gpu_id, dataset, model, sb, cfg, seed, lr, results, lock):
    tag = f"{cfg['processor_type']}_L{cfg['n_layers']}H{cfg['hidden_dim']}_M{cfg['M']}_k{cfg['k']}"
    node_ckpt = CKPT / f"{dataset}_{sb}_{tag}_seed{seed}_lr{lr}_node_pred.pt"
    link_ckpt = CKPT / f"{dataset}_{sb}_{tag}_seed{seed}_lr{lr}_link_pred.pt"
    rows = []

    label = label_for(dataset, sb, cfg, seed, lr, "node_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, cfg, seed, lr, "node_pred", None, label, node_ckpt))

    label = label_for(dataset, sb, cfg, seed, lr, "link_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, cfg, seed, lr, "link_pred", None, label, link_ckpt))

    if node_ckpt.exists():
        label = label_for(dataset, sb, cfg, seed, lr, "link_pred", "node_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, cfg, seed, lr, "link_pred", node_ckpt, label, None))

    if link_ckpt.exists():
        label = label_for(dataset, sb, cfg, seed, lr, "node_pred", "link_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, cfg, seed, lr, "node_pred", link_ckpt, label, None))

    with lock:
        results.extend(rows)
        _flush_csv(results)


def load_existing():
    if not SUMMARY.exists():
        return set(), []
    with open(SUMMARY) as f:
        existing = list(csv.DictReader(f))
    done = {r["label"] for r in existing if r.get("test_at_best_val")}
    return done, existing


def _flush_csv(results):
    if not results:
        return
    fields = list(results[0].keys())
    tmp = SUMMARY.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    tmp.replace(SUMMARY)


def worker(gpu_id, q, results, lock):
    while True:
        item = q.get()
        if item is None:
            q.task_done()
            break
        dataset, model, sb, cfg, seed, lr = item
        try:
            run_combo(gpu_id, dataset, model, sb, cfg, seed, lr, results, lock)
            print(
                f"[GPU{gpu_id}] DONE {dataset}/{sb}/{cfg['processor_type']}/L{cfg['n_layers']}/M{cfg['M']}/k{cfg['k']}/seed{seed}/lr{lr}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[GPU{gpu_id}] ERROR {item}: {e}", flush=True)
        q.task_done()


def main():
    gpus = [int(x) for x in os.environ.get("GPUS", "").split(",") if x.strip()]
    if not gpus:
        gpus = DEFAULT_GPUS

    done, existing = load_existing()
    configs = build_configs()

    all_combos = [
        (d, m, sb, cfg, s, lr)
        for (d, m, sb) in CELLS
        for cfg in configs
        for s in SEEDS
        for lr in LRS
    ]

    def combo_done(combo):
        d, m, sb, cfg, s, lr = combo
        labels = [
            label_for(d, sb, cfg, s, lr, "node_pred", None),
            label_for(d, sb, cfg, s, lr, "link_pred", None),
            label_for(d, sb, cfg, s, lr, "link_pred", "node_pred"),
            label_for(d, sb, cfg, s, lr, "node_pred", "link_pred"),
        ]
        return all(l in done for l in labels)

    combos = [c for c in all_combos if not combo_done(c)]
    print(
        f"Phase 3 PEARL transfer: {len(all_combos)} combos ({len(configs)} configs); "
        f"{len(combos)} to do; GPUs {gpus}",
        flush=True,
    )

    q: Queue = Queue()
    for c in combos:
        q.put(c)

    results: list[dict] = list(existing)
    lock = threading.Lock()
    threads = []
    for g in gpus:
        t = threading.Thread(target=worker, args=(g, q, results, lock), daemon=False)
        t.start()
        threads.append(t)

    q.join()
    for _ in gpus:
        q.put(None)
    for t in threads:
        t.join()

    print(f"ALL DONE — {len(results)} rows -> {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
