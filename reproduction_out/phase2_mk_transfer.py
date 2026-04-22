"""Phase 2 transfer sweep: (M, k) on the full 4-run protocol, on two cells.

For each (dataset, sb, M, k, seed, lr) combo, runs 4 training jobs:
  1. Pretrain from scratch on node_pred  -> save node ckpt
  2. Pretrain from scratch on link_pred  -> save link ckpt
  3. Adapt node ckpt to link_pred (head-only)
  4. Adapt link ckpt to node_pred (head-only)

k must be consistent across pretrain and adapt because the symmetry-breaking
model's input dim = hidden + k; changing k would break checkpoint shapes.

Resumable at combo granularity: if all 4 run labels for a combo are already in
summary.csv, the combo is skipped.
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
OUT = REPO / "reproduction_out" / "phase2_mk_transfer"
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
M_VALUES = [10, 20, 50, 100, 200]
K_VALUES = [1, 4, 16, 64]
SEEDS = [42, 0, 1]
LRS = [0.01, 0.001]
DEFAULT_GPUS = [1, 4]


def label_for(dataset, sb, M, k, seed, lr, task, pretrain):
    pre = pretrain if pretrain else "scratch"
    return f"p2_{dataset}_{sb}_M{M}_k{k}_seed{seed}_lr{lr}_{task}_from-{pre}"


def run_one(gpu_id, dataset, model, sb, M, k, seed, lr, task, pretrained_ckpt, label, ckpt_save=None):
    log_file = LOG / f"{label}.log"
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", task,
        "--model", model,
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64",
        "--num_layers", "2",
        "--n_breakings", str(M),
        "--random_breakings",
        "--random_dim", str(k),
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
        "M": M, "k": k, "seed": seed, "lr": lr, "task": task,
        "pretrain": "scratch" if pretrained_ckpt is None else Path(pretrained_ckpt).stem,
        "test_at_best_val": test_at_bv, "best_val": best_val,
        "return_code": res.returncode, "time_sec": round(dt, 1),
    }


def run_combo(gpu_id, dataset, model, sb, M, k, seed, lr, results, lock):
    node_ckpt = CKPT / f"{dataset}_{sb}_M{M}_k{k}_seed{seed}_lr{lr}_node_pred.pt"
    link_ckpt = CKPT / f"{dataset}_{sb}_M{M}_k{k}_seed{seed}_lr{lr}_link_pred.pt"
    rows = []

    # 1. Pretrain node
    label = label_for(dataset, sb, M, k, seed, lr, "node_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, M, k, seed, lr, "node_pred", None, label, node_ckpt))

    # 2. Pretrain link
    label = label_for(dataset, sb, M, k, seed, lr, "link_pred", None)
    rows.append(run_one(gpu_id, dataset, model, sb, M, k, seed, lr, "link_pred", None, label, link_ckpt))

    # 3. Adapt node -> link
    if node_ckpt.exists():
        label = label_for(dataset, sb, M, k, seed, lr, "link_pred", "node_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, M, k, seed, lr, "link_pred", node_ckpt, label, None))

    # 4. Adapt link -> node
    if link_ckpt.exists():
        label = label_for(dataset, sb, M, k, seed, lr, "node_pred", "link_pred")
        rows.append(run_one(gpu_id, dataset, model, sb, M, k, seed, lr, "node_pred", link_ckpt, label, None))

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
        dataset, model, sb, M, k, seed, lr = item
        try:
            run_combo(gpu_id, dataset, model, sb, M, k, seed, lr, results, lock)
            print(
                f"[GPU{gpu_id}] DONE {dataset}/{sb}/M{M}/k{k}/seed{seed}/lr{lr}",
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

    def combo_done(dataset, sb, M, k, seed, lr):
        labels = [
            label_for(dataset, sb, M, k, seed, lr, "node_pred", None),
            label_for(dataset, sb, M, k, seed, lr, "link_pred", None),
            label_for(dataset, sb, M, k, seed, lr, "link_pred", "node_pred"),
            label_for(dataset, sb, M, k, seed, lr, "node_pred", "link_pred"),
        ]
        return all(l in done for l in labels)

    all_combos = [
        (d, m, sb, M, k, s, lr)
        for (d, m, sb) in CELLS
        for M in M_VALUES
        for k in K_VALUES
        for s in SEEDS
        for lr in LRS
    ]
    combos = [c for c in all_combos if not combo_done(c[0], c[2], c[3], c[4], c[5], c[6])]
    print(
        f"Phase 2 transfer: {len(all_combos)} combos total, "
        f"{len(combos)} to do (rest resumed from CSV); GPUs {gpus}",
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
