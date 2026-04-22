"""Phase 1 sweep: find a good (M, k) for random-breakings on one canonical cell.

Cell: Cora, HoloGNN (MP), node_pred from scratch.
Grid:
  M (n_breakings) in {10, 20, 50, 100, 200}
  k (random_dim)  in {1, 4, 16, 64}   # k=1 kept as a minimal-departure control
  lr             in {0.01, 0.001}
  seeds          in {42, 0, 1}

Total: 120 runs. Baseline to compare against: one-hot at (M=8, k=1) -> 81.5 ± 1.2
from reproduction_out/summary.csv.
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
OUT = REPO / "reproduction_out" / "phase1_mk"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"

for d in [LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DATASET = "cora"
M_VALUES = [10, 20, 50, 100, 200]
K_VALUES = [1, 4, 16, 64]
SEEDS = [42, 0, 1]
LRS = [0.01, 0.001]
DEFAULT_GPUS = [1, 4]


def label_for(m, k, seed, lr):
    return f"phase1_cora_mp_M{m}_k{k}_seed{seed}_lr{lr}"


def run_one(gpu_id, m, k, seed, lr):
    label = label_for(m, k, seed, lr)
    log_file = LOG / f"{label}.log"
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", DATASET,
        "--task", "node_pred",
        "--model", "holo",
        "--symmetry_breaking_model", "power_method",
        "--hidden_channels", "64",
        "--num_layers", "2",
        "--n_breakings", str(m),
        "--random_breakings",
        "--random_dim", str(k),
        "--dropout", "0.5",
        "--linear_classifier",
        "--n_epochs", "500",
        "--lr", str(lr),
        "--seed", str(seed),
    ]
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
    return {
        "label": label, "M": m, "k": k, "seed": seed, "lr": lr,
        "test_at_best_val": test_at_bv, "best_val": best_val,
        "return_code": res.returncode, "time_sec": round(dt, 1),
    }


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
        m, k, seed, lr = item
        try:
            row = run_one(gpu_id, m, k, seed, lr)
            with lock:
                results.append(row)
                _flush_csv(results)
            val = row["test_at_best_val"]
            tag = f"{val:.4f}" if val is not None else "FAIL"
            print(
                f"[GPU{gpu_id}] DONE M={m} k={k} seed={seed} lr={lr} -> {tag}",
                flush=True,
            )
        except Exception as e:
            print(f"[GPU{gpu_id}] ERROR {item}: {e}", flush=True)
        q.task_done()


def load_existing():
    """Return set of completed labels from the CSV, if any."""
    if not SUMMARY.exists():
        return set(), []
    with open(SUMMARY) as f:
        existing = list(csv.DictReader(f))
    done = {r["label"] for r in existing if r.get("test_at_best_val")}
    return done, existing


def main():
    gpus = [int(x) for x in os.environ.get("GPUS", "").split(",") if x.strip()]
    if not gpus:
        gpus = DEFAULT_GPUS

    done, existing = load_existing()
    combos = [
        (m, k, s, lr)
        for m in M_VALUES
        for k in K_VALUES
        for s in SEEDS
        for lr in LRS
        if label_for(m, k, s, lr) not in done
    ]
    print(
        f"Phase 1: {len(combos)} runs to do ({len(done)} already complete); GPUs {gpus}",
        flush=True,
    )

    q: Queue = Queue()
    for c in combos:
        q.put(c)

    results: list[dict] = list(existing)  # keep completed rows in the CSV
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
