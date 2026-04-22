"""Verify that applying WD=5e-4 to the adapt-phase MLP (per paper Appendix E.2
"node-level tasks: ... weight decay of 5e-4") closes the link->node reproduction
gap. Uses existing link_pred pretrain checkpoints from the Table 4 reproduction.

Sweep:
  - cells: (cora, holo, power_method), (citeseer, holo, gnn)
  - target: node_pred (adapt), pretrained on link_pred
  - grid: 3 seeds x 2 pretrain-LRs (ckpt) x 2 adapt-LRs
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path("/lfs/ampere7/0/justingu/tmp/holognn")
CKPT_DIR = REPO / "reproduction_out" / "checkpoints"
OUT = REPO / "reproduction_out" / "verify_wd_fix"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"
for d in [LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CELLS = [
    ("cora", "power_method"),
    ("citeseer", "gnn"),
]
SEEDS = [42, 0, 1]
PRETRAIN_LRS = [0.01, 0.001]
ADAPT_LRS = [0.01, 0.001]

GPU = "0"


def ckpt_for(dataset, sb, seed, pre_lr):
    return CKPT_DIR / f"{dataset}_holo-{sb}_seed{seed}_lr{pre_lr}_link_pred.pt"


def run_one(dataset, sb, seed, pre_lr, adapt_lr):
    ckpt = ckpt_for(dataset, sb, seed, pre_lr)
    if not ckpt.exists():
        return None
    label = f"wdfix_{dataset}_{sb}_seed{seed}_prelr{pre_lr}_adaptlr{adapt_lr}_l2n"
    log_file = LOG / f"{label}.log"
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", "node_pred",
        "--model", "holo",
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64", "--num_layers", "2",
        "--n_breakings", "8",
        "--dropout", "0.5", "--linear_classifier",
        "--n_epochs", "500", "--lr", str(adapt_lr),
        "--seed", str(seed),
        "--pretrained_path", str(ckpt),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(WANDB_DIR)
    env["WANDB_RUN_ID"] = label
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
        "label": label, "dataset": dataset, "sb": sb, "seed": seed,
        "pretrain_lr": pre_lr, "adapt_lr": adapt_lr,
        "test_at_best_val": float(tbv[-1]) if tbv else None,
        "best_val": max((float(v) for v in vals), default=None),
        "return_code": res.returncode, "time_sec": round(dt, 1),
    }


def main():
    rows = []
    total = len(CELLS) * len(SEEDS) * len(PRETRAIN_LRS) * len(ADAPT_LRS)
    i = 0
    for (ds, sb) in CELLS:
        for s in SEEDS:
            for pl in PRETRAIN_LRS:
                for al in ADAPT_LRS:
                    i += 1
                    r = run_one(ds, sb, s, pl, al)
                    if r is None:
                        print(f"[{i}/{total}] SKIP (no ckpt): {ds}/{sb}/seed{s}/prelr{pl}")
                        continue
                    rows.append(r)
                    print(f"[{i}/{total}] {r['label']}: test={r['test_at_best_val']} val={r['best_val']} rc={r['return_code']} ({r['time_sec']}s)", flush=True)
                    # flush csv each time
                    with open(SUMMARY, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)
    print(f"DONE — {len(rows)} rows -> {SUMMARY}")


if __name__ == "__main__":
    main()
