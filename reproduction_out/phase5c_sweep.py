"""Phase 5c — 4A sparse-per-pass, full (M, k) × Phase 5 LR grid, head_only adapt.

If any (M, k) combination under the Phase 5 LR grid recovers a 4A win, this sweep
finds it. Phase 5b pinned (M, k) at Phase-4-best winners and found no surviving
lift; this sweep re-checks whether a *different* (M, k) surfaces one under wider LR.

Grid:
  - cells: (cora, MP), (citeseer, GNN)
  - (M, k) ∈ {10, 20, 50, 100} × {1, 4, 16, 64}  (16 combos)
  - pretrain tasks: node_pred, link_pred
  - seeds: {42, 0, 1}
  - LRs: {0.05, 0.01, 0.005, 0.001, 0.0005}
  - adapt_mode: head_only only (paper protocol)
  - dropout=0.5, WD=5e-4 pinned for all tasks (Phase 5 finding)

Run counts:
  - Pretrain: 2 × 2 × 16 × 3 × 5 = 960
  - Adapt:    2 × 2 × 16 × 3 × 5 = 960  (best-val pretrain per seed × 5 adapt_LRs)
  - Total: 1920 runs ≈ 3.5 hours on 2 GPUs.

GPUs 5/6. Resume-safe via summary.csv.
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
OUT = REPO / "reproduction_out" / "phase5c_sweep"
CKPT = OUT / "checkpoints"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"
for d in [CKPT, LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CELLS = [("cora", "power_method"), ("citeseer", "gnn")]
SEEDS = [42, 0, 1]
LRS = [0.05, 0.01, 0.005, 0.001, 0.0005]
MS = [10, 20, 50, 100]
KS = [1, 4, 16, 64]
GPUS = ["5", "6"]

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


def base_cmd(dataset, sb, task, seed, lr, m, k):
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", task,
        "--model", "holo",
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64", "--num_layers", "2",
        "--n_breakings", str(m),
        "--random_breakings", "--random_breakings_mode", "sparse_topk",
        "--random_dim", str(k),
        "--n_epochs", "500", "--lr", str(lr),
        "--seed", str(seed),
        "--dropout", "0.5",
        "--weight_decay", "5e-4",
    ]
    if task == "node_pred":
        cmd += ["--linear_classifier"]
    return cmd


def save_ckpt(label, dst):
    cands = list(WANDB_DIR.glob(f"**/*{label}*/**/holo-*.pt"))
    if not cands:
        cands = sorted(WANDB_DIR.glob("**/holo-*.pt"), key=lambda p: p.stat().st_mtime)[-1:]
    if cands:
        shutil.copy(cands[-1], dst)
        return True
    return False


FIELDS = [
    "label", "stage", "dataset", "sb", "task", "M", "k", "seed", "lr",
    "adapt_mode", "pretrain_label",
    "test_at_best_val", "best_val", "return_code", "time_sec",
]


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


def pretrain_label(ds, sb, task, seed, lr, m, k):
    return f"p5c_pre_{ds}_{sb}_{task}_M{m}_k{k}_seed{seed}_lr{lr}"


def adapt_label(ds, sb, src, dst, seed, alr, m, k):
    return f"p5c_adp_{ds}_{sb}_from-{src}_to-{dst}_M{m}_k{k}_seed{seed}_alr{alr}"


def stage1_jobs():
    jobs = []
    for (ds, sb) in CELLS:
        for task in ("node_pred", "link_pred"):
            for m in MS:
                for k in KS:
                    for seed in SEEDS:
                        for lr in LRS:
                            jobs.append(dict(kind="pretrain", ds=ds, sb=sb, task=task,
                                             M=m, k=k, seed=seed, lr=lr))
    return jobs


def run_pretrain_job(c, gpu, rows, done):
    label = pretrain_label(c["ds"], c["sb"], c["task"], c["seed"], c["lr"], c["M"], c["k"])
    if label in done:
        return
    print(f"[gpu{gpu}][P1] {label}", flush=True)
    log_file = LOG / f"{label}.log"
    cmd = base_cmd(c["ds"], c["sb"], c["task"], c["seed"], c["lr"], c["M"], c["k"])
    r = run(cmd, make_env(label, gpu), log_file)
    if r["return_code"] == 0:
        save_ckpt(label, CKPT / f"{label}.pt")
    row = dict(label=label, stage="pretrain", dataset=c["ds"], sb=c["sb"], task=c["task"],
               M=c["M"], k=c["k"], seed=c["seed"], lr=c["lr"],
               adapt_mode="", pretrain_label="", **r)
    with SUMMARY_LOCK:
        rows.append(row)
    flush(rows)


def pick_best_pretrain(rows, ds, sb, task, seed, m, k):
    """Best-val pretrain for this (ds, sb, task, seed, M, k) across LR."""
    cands = [r for r in rows
             if r["stage"] == "pretrain" and r["dataset"] == ds and r["sb"] == sb
             and r["task"] == task and int(r["seed"]) == seed
             and int(r["M"]) == m and int(r["k"]) == k
             and r.get("best_val") and float(r.get("best_val")) > 0
             and (CKPT / f"{r['label']}.pt").exists()]
    if not cands:
        return None
    cands.sort(key=lambda r: -float(r["best_val"]))
    return cands[0]


def stage2_jobs(rows):
    jobs = []
    for (ds, sb) in CELLS:
        for src, dst in [("node_pred", "link_pred"), ("link_pred", "node_pred")]:
            for m in MS:
                for k in KS:
                    for seed in SEEDS:
                        pre = pick_best_pretrain(rows, ds, sb, src, seed, m, k)
                        if pre is None:
                            continue
                        for alr in LRS:
                            jobs.append(dict(kind="adapt", ds=ds, sb=sb, src=src, dst=dst,
                                             M=m, k=k, seed=seed, alr=alr, pre=pre))
    return jobs


def run_adapt_job(c, gpu, rows, done):
    label = adapt_label(c["ds"], c["sb"], c["src"], c["dst"], c["seed"], c["alr"], c["M"], c["k"])
    if label in done:
        return
    pre = c["pre"]
    print(f"[gpu{gpu}][P2] {label}", flush=True)
    log_file = LOG / f"{label}.log"
    cmd = base_cmd(c["ds"], c["sb"], c["dst"], c["seed"], c["alr"], c["M"], c["k"])
    cmd += ["--pretrained_path", str(CKPT / f"{pre['label']}.pt"),
            "--adapt_mode", "head_only"]
    r = run(cmd, make_env(label, gpu), log_file)
    row = dict(label=label, stage="adapt", dataset=c["ds"], sb=c["sb"], task=c["dst"],
               M=c["M"], k=c["k"], seed=c["seed"], lr=c["alr"],
               adapt_mode="head_only", pretrain_label=pre["label"], **r)
    with SUMMARY_LOCK:
        rows.append(row)
    flush(rows)


def worker(gpu, q, rows, done, stage):
    while True:
        try:
            c = q.get_nowait()
        except Exception:
            return
        try:
            if stage == 1:
                run_pretrain_job(c, gpu, rows, done)
            else:
                run_adapt_job(c, gpu, rows, done)
        except Exception as e:
            print(f"[gpu{gpu}] ERROR: {e}", flush=True)
        q.task_done()


def main():
    t_start = time.time()
    rows = load_existing()
    done = done_labels(rows)
    print(f"Resuming with {len(done)} labels already done", flush=True)

    # Stage 1
    s1 = [c for c in stage1_jobs()
          if pretrain_label(c["ds"], c["sb"], c["task"], c["seed"], c["lr"], c["M"], c["k"]) not in done]
    print(f"Stage 1: {len(s1)} pretrain jobs remaining (of 960 total)", flush=True)
    q = Queue()
    for c in s1:
        q.put(c)
    threads = [threading.Thread(target=worker, args=(g, q, rows, done, 1)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Stage 1 done at t+{time.time()-t_start:.0f}s", flush=True)

    # Reload
    rows = load_existing()
    done = done_labels(rows)

    # Stage 2
    s2 = [c for c in stage2_jobs(rows)
          if adapt_label(c["ds"], c["sb"], c["src"], c["dst"], c["seed"], c["alr"], c["M"], c["k"]) not in done]
    print(f"Stage 2: {len(s2)} adapt jobs remaining (of ~960 total)", flush=True)
    q = Queue()
    for c in s2:
        q.put(c)
    threads = [threading.Thread(target=worker, args=(g, q, rows, done, 2)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Stage 2 done at t+{time.time()-t_start:.0f}s", flush=True)

    # Sentinel
    (OUT / "DONE").write_text(f"finished at t+{time.time()-t_start:.0f}s\n{len(rows)} rows\n")
    print(f"ALL DONE — {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
