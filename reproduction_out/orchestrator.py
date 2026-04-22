"""Orchestrator for the Planetoid reproduction sweep (Table 4 of HoloGNN paper).

For each (dataset, model, seed, lr) combo, runs 4 training jobs in sequence:
  1. Pretrain from scratch on node_pred -> save checkpoint
  2. Pretrain from scratch on link_pred -> save checkpoint
  3. Adapt node_pred checkpoint to link_pred target (head-only retrain)
  4. Adapt link_pred checkpoint to node_pred target (head-only retrain)

Combos are sharded across the GPU workers and each runs sequentially on its
assigned GPU. Results are streamed to summary.csv as they complete.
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
OUT = REPO / "reproduction_out"
CKPT = OUT / "checkpoints"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"

for d in [CKPT, LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DATASETS = ["cora", "citeseer", "pubmed"]
MODELS = [
    ("holo", "power_method"),
    ("holo", "gnn"),
    ("gcn", "na"),
]
SEEDS = [42, 0, 1]
LRS = [0.01, 0.001]

# GPU IDs to use. Can be overridden by setting GPUS env var (comma-separated).
DEFAULT_GPUS = [0, 1, 4]


def label_for(dataset, model, sb, seed, lr, task, pretrain):
    pre = pretrain if pretrain else "scratch"
    return f"{dataset}_{model}-{sb}_seed{seed}_lr{lr}_{task}_from-{pre}"


def run_one(gpu_id, dataset, model, sb, seed, lr, task, pretrained_ckpt, label, ckpt_save=None):
    """Run one main_planetoid.py invocation, return a row dict."""
    log_file = LOG / f"{label}.log"
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", task,
        "--model", model,
        "--hidden_channels", "64",
        "--num_layers", "2",
        "--n_breakings", "8",
        "--n_epochs", "500",
        "--lr", str(lr),
        "--seed", str(seed),
    ]
    if model == "holo":
        cmd += ["--symmetry_breaking_model", sb]
    if task == "node_pred":
        cmd += ["--dropout", "0.5", "--linear_classifier"]
    if pretrained_ckpt is not None:
        cmd += ["--pretrained_path", str(pretrained_ckpt)]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(WANDB_DIR)
    env["WANDB_RUN_ID"] = label  # so the wandb run dir name contains the label

    t0 = time.time()
    with open(log_file, "w") as f:
        f.write(f"# CMD: {' '.join(cmd)}\n")
        f.write(f"# ENV: CUDA_VISIBLE_DEVICES={gpu_id}\n")
        f.flush()
        result = subprocess.run(
            cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
        )
    dt = time.time() - t0

    log_text = log_file.read_text()
    tbv_matches = re.findall(r"Test @ Best Val ([\d.]+)", log_text)
    test_at_bv = float(tbv_matches[-1]) if tbv_matches else None
    val_matches = re.findall(r"Val: ([\d.]+)", log_text)
    best_val = max(float(v) for v in val_matches) if val_matches else None

    ckpt_found = None
    if result.returncode == 0 and ckpt_save is not None:
        pattern = f"{model}-{task}.pt"
        candidates = list(WANDB_DIR.glob(f"**/*{label}*/**/{pattern}"))
        if not candidates:
            candidates = sorted(
                WANDB_DIR.glob(f"**/{pattern}"),
                key=lambda p: p.stat().st_mtime,
            )[-1:]
        if candidates:
            ckpt_found = candidates[-1]
            shutil.copy(ckpt_found, ckpt_save)

    return {
        "label": label,
        "dataset": dataset,
        "model": model,
        "sb": sb,
        "seed": seed,
        "lr": lr,
        "task": task,
        "pretrain": "scratch" if pretrained_ckpt is None else Path(pretrained_ckpt).stem,
        "test_at_best_val": test_at_bv,
        "best_val": best_val,
        "return_code": result.returncode,
        "time_sec": round(dt, 1),
        "ckpt_saved": str(ckpt_save) if ckpt_save and ckpt_save.exists() else "",
    }


def run_combo(gpu_id, dataset, model, sb, seed, lr, results_list, lock):
    node_ckpt = CKPT / f"{dataset}_{model}-{sb}_seed{seed}_lr{lr}_node_pred.pt"
    link_ckpt = CKPT / f"{dataset}_{model}-{sb}_seed{seed}_lr{lr}_link_pred.pt"
    rows = []

    # Step 1: pretrain node_pred from scratch -> save node_ckpt
    label = label_for(dataset, model, sb, seed, lr, "node_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, seed, lr, "node_pred", None, label, node_ckpt))

    # Step 2: pretrain link_pred from scratch -> save link_ckpt
    label = label_for(dataset, model, sb, seed, lr, "link_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, seed, lr, "link_pred", None, label, link_ckpt))

    # Step 3: adapt node_pred -> link_pred (target=link_pred, pretrain=node_ckpt)
    if node_ckpt.exists():
        label = label_for(dataset, model, sb, seed, lr, "link_pred", "node_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, seed, lr, "link_pred", node_ckpt, label, None))

    # Step 4: adapt link_pred -> node_pred (target=node_pred, pretrain=link_ckpt)
    if link_ckpt.exists():
        label = label_for(dataset, model, sb, seed, lr, "node_pred", "link_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, seed, lr, "node_pred", link_ckpt, label, None))

    with lock:
        results_list.extend(rows)
        _flush_csv(results_list)

    return rows


def _flush_csv(results_list):
    if not results_list:
        return
    fields = list(results_list[0].keys())
    tmp = SUMMARY.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results_list)
    tmp.replace(SUMMARY)


def worker(gpu_id, queue, results_list, lock):
    while True:
        item = queue.get()
        if item is None:
            queue.task_done()
            break
        dataset, model, sb, seed, lr = item
        try:
            run_combo(gpu_id, dataset, model, sb, seed, lr, results_list, lock)
            print(f"[GPU{gpu_id}] DONE {dataset} / {model}-{sb} / seed{seed} / lr{lr}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[GPU{gpu_id}] ERROR {item}: {exc}", flush=True)
        queue.task_done()


def main():
    gpus = [int(x) for x in os.environ.get("GPUS", "").split(",") if x.strip()]
    if not gpus:
        gpus = DEFAULT_GPUS

    combos = [
        (d, m, sb, s, lr)
        for d in DATASETS
        for (m, sb) in MODELS
        for s in SEEDS
        for lr in LRS
    ]
    print(
        f"Total combos: {len(combos)} (x4 runs each = {4 * len(combos)} runs). GPUs: {gpus}",
        flush=True,
    )

    q: Queue = Queue()
    for c in combos:
        q.put(c)

    results_list: list[dict] = []
    lock = threading.Lock()
    threads = []
    for g in gpus:
        t = threading.Thread(target=worker, args=(g, q, results_list, lock), daemon=False)
        t.start()
        threads.append(t)

    q.join()
    for _ in gpus:
        q.put(None)
    for t in threads:
        t.join()

    print(f"ALL DONE — {len(results_list)} rows written to {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
