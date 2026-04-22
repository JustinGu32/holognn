"""Phase 5d — re-run node_pred scratch under --paper_optimizer to close reproduction gap.

Motivation: our previous optimizer applied WD=5e-4 globally for node_pred, but
upstream main_planetoid.py (https://github.com/beabevi/holognn.git, lines 129-142)
uses a per-group optimizer that puts WD=5e-4 on GCN+tuple_encoder and WD=0 on
the MLP head. This sweep re-runs node_pred scratch with the new --paper_optimizer
flag (which replicates upstream exactly) to confirm the gap vs paper closes.

Grid:
  - cells: (cora, power_method), (citeseer, gnn)
  - seeds: {42, 0, 1}
  - LRs: {0.05, 0.01, 0.005, 0.001, 0.0005}
  - variants:
      * one-hot (paper baseline): M=8, no --random_breakings
      * 4A sparse-per-pass: (M, k) pinned per Phase 5b = {cora:(50,16), citeseer:(10,16)}
  - Total: 2 cells × 3 seeds × 5 LRs × 2 variants = 60 runs.

GPUs 2/3. Resume-safe via summary.csv.
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from queue import Queue

REPO = Path("/lfs/ampere7/0/justingu/tmp/holognn")
OUT = REPO / "reproduction_out" / "phase5d_paperopt"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"
for d in [LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CELLS = [("cora", "power_method"), ("citeseer", "gnn")]
SEEDS = [42, 0, 1]
LRS = [0.05, 0.01, 0.005, 0.001, 0.0005]
GPUS = ["2", "3"]

# 4A (M, k) pinned per cell (Phase 5b winners for node_pred)
MK_4A = {
    ("cora", "power_method"): (50, 16),
    ("citeseer", "gnn"):      (10, 16),
}

SUMMARY_LOCK = threading.Lock()


def run(cmd, env, log_file):
    t0 = time.time()
    with open(log_file, "w") as f:
        f.write(f"# CMD: {' '.join(cmd)}\n")
        f.flush()
        res = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    dt = time.time() - t0
    txt = log_file.read_text()
    tbv = re.findall(r"Test @ Best Val ([\d.]+)", txt)
    vals = re.findall(r"Val: ([\d.]+)", txt)
    return {
        "test_at_best_val": float(tbv[-1]) if tbv else None,
        "best_val": max((float(v) for v in vals), default=None),
        "return_code": res.returncode,
        "time_sec": round(dt, 1),
    }


def make_env(label, gpu):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(WANDB_DIR)
    env["WANDB_RUN_ID"] = label
    return env


def build_cmd(ds, sb, seed, lr, variant):
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", ds,
        "--task", "node_pred",
        "--model", "holo",
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64", "--num_layers", "2",
        "--n_epochs", "500", "--lr", str(lr),
        "--seed", str(seed),
        "--dropout", "0.5",
        "--linear_classifier",
        "--paper_optimizer",
    ]
    if variant == "onehot":
        cmd += ["--n_breakings", "8"]
    else:  # 4A
        m, k = MK_4A[(ds, sb)]
        cmd += [
            "--n_breakings", str(m),
            "--random_breakings", "--random_breakings_mode", "sparse_topk",
            "--random_dim", str(k),
        ]
    return cmd


def label_of(ds, sb, seed, lr, variant):
    return f"p5d_{variant}_{ds}_{sb}_seed{seed}_lr{lr}"


FIELDS = ["label", "variant", "dataset", "sb", "seed", "lr",
          "test_at_best_val", "best_val", "return_code", "time_sec"]


def load_existing():
    if not SUMMARY.exists():
        return []
    with open(SUMMARY) as f:
        return list(csv.DictReader(f))


def flush(rows):
    with SUMMARY_LOCK:
        tmp = SUMMARY.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(SUMMARY)


def done_labels(rows):
    return {r["label"] for r in rows if r.get("test_at_best_val")}


def all_jobs():
    jobs = []
    for (ds, sb) in CELLS:
        for variant in ("onehot", "4A"):
            for seed in SEEDS:
                for lr in LRS:
                    jobs.append(dict(ds=ds, sb=sb, variant=variant, seed=seed, lr=lr))
    return jobs


def run_job(c, gpu, rows, done):
    label = label_of(c["ds"], c["sb"], c["seed"], c["lr"], c["variant"])
    if label in done:
        return
    print(f"[gpu{gpu}] {label}", flush=True)
    log_file = LOG / f"{label}.log"
    cmd = build_cmd(c["ds"], c["sb"], c["seed"], c["lr"], c["variant"])
    r = run(cmd, make_env(label, gpu), log_file)
    row = dict(label=label, variant=c["variant"], dataset=c["ds"], sb=c["sb"],
               seed=c["seed"], lr=c["lr"], **r)
    with SUMMARY_LOCK:
        rows.append(row)
    flush(rows)


def worker(gpu, q, rows, done):
    while True:
        try:
            c = q.get_nowait()
        except Exception:
            return
        try:
            run_job(c, gpu, rows, done)
        except Exception as e:
            print(f"[gpu{gpu}] ERROR: {e}", flush=True)
        q.task_done()


def main():
    t0 = time.time()
    rows = load_existing()
    done = done_labels(rows)
    print(f"Resuming with {len(done)} labels already done", flush=True)
    jobs = [c for c in all_jobs()
            if label_of(c["ds"], c["sb"], c["seed"], c["lr"], c["variant"]) not in done]
    print(f"Remaining: {len(jobs)} / 60 runs", flush=True)

    q = Queue()
    for c in jobs:
        q.put(c)
    threads = [threading.Thread(target=worker, args=(g, q, rows, done)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    (OUT / "DONE").write_text(f"finished at t+{time.time()-t0:.0f}s\n{len(rows)} rows\n")
    print(f"ALL DONE — {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
