"""Phase 5b — 4A sparse-per-pass under Phase 5 head_only protocol.

Scope: 2 cells × Phase-4-best (M, k) per pretrain task × 3 seeds × 5 LRs × head_only adapt.
  - Pretrain: 60 runs (2 cells × 2 tasks × 3 seeds × 5 LRs)
  - Adapt head_only: 60 runs (2 cells × 2 directions × 3 seeds × 5 adapt_LRs)
Total: 120 runs.

Hyperparameters pinned per paper Appendix E.2 + Phase 5 findings:
  - hidden=64, num_layers=2, n_epochs=500 (paper)
  - dropout=0.5, WD=5e-4 for all tasks (Phase 5: this combo won for link_pred too)
  - adapt_mode=head_only (paper page 9; no tuple_head)

(M, k) per (cell, pretrain_task) from Phase 4 best-val winners:
  - (cora, MP, node_pred):   (50, 16)
  - (cora, MP, link_pred):   (10, 1)
  - (citeseer, GNN, node):   (10, 16)
  - (citeseer, GNN, link):   (20, 64)

GPUs 5 and 6, 2 concurrent workers. Resume-safe via summary.csv.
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
OUT = REPO / "reproduction_out" / "phase5b_sweep"
CKPT = OUT / "checkpoints"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"
for d in [CKPT, LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CELLS = [("cora", "power_method"), ("citeseer", "gnn")]
SEEDS = [42, 0, 1]
LRS = [0.05, 0.01, 0.005, 0.001, 0.0005]
GPUS = ["5", "6"]

# (cell_ds, cell_sb, pretrain_task) -> (M, k)
MK = {
    ("cora", "power_method", "node_pred"): (50, 16),
    ("cora", "power_method", "link_pred"): (10, 1),
    ("citeseer", "gnn",      "node_pred"): (10, 16),
    ("citeseer", "gnn",      "link_pred"): (20, 64),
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


# ---------- Stage 1 — pretrain ----------
def pretrain_label(ds, sb, task, seed, lr, m, k):
    return f"p5b_pre_{ds}_{sb}_{task}_M{m}_k{k}_seed{seed}_lr{lr}"


def stage1_jobs():
    jobs = []
    for (ds, sb) in CELLS:
        for task in ("node_pred", "link_pred"):
            m, k = MK[(ds, sb, task)]
            for seed in SEEDS:
                for lr in LRS:
                    jobs.append(dict(kind="pretrain", ds=ds, sb=sb, task=task,
                                     M=m, k=k, seed=seed, lr=lr))
    return jobs


def run_pretrain_job(c, gpu, rows, done):
    label = pretrain_label(c["ds"], c["sb"], c["task"], c["seed"], c["lr"], c["M"], c["k"])
    if label in done:
        return None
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
    return label


# ---------- Stage 2 — adapt head_only ----------
def adapt_label(ds, sb, src, dst, seed, alr, m, k):
    return f"p5b_adp_{ds}_{sb}_from-{src}_to-{dst}_M{m}_k{k}_seed{seed}_alr{alr}"


def pick_best_pretrain(rows, ds, sb, task, seed):
    cands = [r for r in rows
             if r["stage"] == "pretrain" and r["dataset"] == ds and r["sb"] == sb
             and r["task"] == task and int(r["seed"]) == seed
             and r.get("best_val") and float(r.get("best_val")) > 0
             and (CKPT / f"{r['label']}.pt").exists()]
    if not cands:
        return None
    cands.sort(key=lambda r: -float(r["best_val"]))
    return cands[0]


def stage2_jobs(rows):
    jobs = []
    for (ds, sb) in CELLS:
        for seed in SEEDS:
            for src, dst in [("node_pred", "link_pred"), ("link_pred", "node_pred")]:
                m, k = MK[(ds, sb, src)]
                pre = pick_best_pretrain(rows, ds, sb, src, seed)
                if pre is None:
                    continue
                for alr in LRS:
                    jobs.append(dict(kind="adapt", ds=ds, sb=sb, src=src, dst=dst,
                                     M=m, k=k, seed=seed, alr=alr, pre=pre))
    return jobs


def run_adapt_job(c, gpu, rows, done):
    label = adapt_label(c["ds"], c["sb"], c["src"], c["dst"], c["seed"], c["alr"], c["M"], c["k"])
    if label in done:
        return None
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
    return label


# ---------- Worker pool ----------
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
    rows = load_existing()
    done = done_labels(rows)
    print(f"Resuming with {len(done)} labels already done", flush=True)

    # Stage 1 — parallel across GPUs
    s1 = stage1_jobs()
    print(f"Stage 1: {len(s1)} pretrain jobs across GPUs {GPUS}", flush=True)
    q = Queue()
    for c in s1:
        q.put(c)
    threads = [threading.Thread(target=worker, args=(g, q, rows, done, 1)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("Stage 1 done", flush=True)

    # Re-read rows to get Stage 1 results for Stage 2 planning
    rows = load_existing()
    done = done_labels(rows)

    # Stage 2
    s2 = stage2_jobs(rows)
    print(f"Stage 2: {len(s2)} adapt jobs across GPUs {GPUS}", flush=True)
    q = Queue()
    for c in s2:
        q.put(c)
    threads = [threading.Thread(target=worker, args=(g, q, rows, done, 2)) for g in GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Stage 2 done — {len(rows)} rows -> {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
