"""Phase 5 — paper-compatible hyperparameter sweep to try to close the reproduction gap.

Stage 1 (pretrain):
  - node_pred pretrain: paper-spec (dropout=0.5, WD=5e-4, linear head), sweep LR
  - link_pred pretrain: paper-silent on dropout/WD, sweep LR × dropout × WD

Stage 2 (adapt): for each (cell, task, seed), pick best-val pretrain ckpt; sweep
  adapt_LR × adapt_mode ∈ {head_only, tuple_head}.

All knobs traced to paper Appendix E.2 (architecture, dropout/WD on node tasks,
epochs, seeds). Appendix E is silent on LR grid for Planetoid — the {0.01, 0.001}
used in Phase 1 was bleed-over from the MovieLens / Molhiv sections, not
prescribed for Planetoid. This sweep widens LR to {0.05, 0.01, 0.005, 0.001, 0.0005}
for both pretrain and adapt; other knobs pinned per Appendix E.
Note: `sweep_planetoid.py` in a sibling project directory was authored by the
user for PEARL+HoloGNN experiments and is NOT the authors' sweep — the authors'
public repo ships no sweep script.

GPU 0 only. Resume-safe via summary.csv.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

REPO = Path("/lfs/ampere7/0/justingu/tmp/holognn")
OUT = REPO / "reproduction_out" / "phase5_sweep"
CKPT = OUT / "checkpoints"
LOG = OUT / "logs"
WANDB_DIR = OUT / "wandb_runs"
SUMMARY = OUT / "summary.csv"
for d in [CKPT, LOG, WANDB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CELLS = [
    ("cora", "power_method"),
    ("cora", "gnn"),
    ("citeseer", "power_method"),
    ("citeseer", "gnn"),
]
SEEDS = [42, 0, 1]
LRS = [0.05, 0.01, 0.005, 0.001, 0.0005]

# link_pred-only sweep dims (paper silent on these)
LINK_DROPOUTS = [0.0, 0.5]
LINK_WDS = [0.0, 5e-4]

ADAPT_MODES = ["head_only", "tuple_head"]
GPU = "0"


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


def make_env(label):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(WANDB_DIR)
    env["WANDB_RUN_ID"] = label
    return env


def base_cmd(dataset, sb, task, seed, lr, dropout, wd):
    cmd = [
        "python", "main_planetoid.py",
        "--dataset_name", dataset,
        "--task", task,
        "--model", "holo",
        "--symmetry_breaking_model", sb,
        "--hidden_channels", "64", "--num_layers", "2",
        "--n_breakings", "8",
        "--n_epochs", "500", "--lr", str(lr),
        "--seed", str(seed),
    ]
    if task == "node_pred":
        cmd += ["--dropout", "0.5", "--linear_classifier"]
    else:
        cmd += ["--dropout", str(dropout)]
    if wd >= 0:
        cmd += ["--weight_decay", str(wd)]
    return cmd


def save_ckpt(label, dst):
    """Copy the wandb-saved ckpt for this label to dst."""
    # main_planetoid saves to wandb.run.dir/<model>-<task>.pt
    cands = list(WANDB_DIR.glob(f"**/*{label}*/**/holo-*.pt"))
    if not cands:
        cands = sorted(WANDB_DIR.glob("**/holo-*.pt"), key=lambda p: p.stat().st_mtime)[-1:]
    if cands:
        shutil.copy(cands[-1], dst)
        return True
    return False


# ---------- CSV I/O ----------
FIELDS = [
    "label", "stage", "dataset", "sb", "task", "seed", "lr", "dropout", "weight_decay",
    "adapt_mode", "pretrain_label",
    "test_at_best_val", "best_val", "return_code", "time_sec",
]


def load_existing():
    if not SUMMARY.exists():
        return []
    with open(SUMMARY) as f:
        return list(csv.DictReader(f))


def flush(rows):
    tmp = SUMMARY.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(SUMMARY)


def done_labels(rows):
    return {r["label"] for r in rows if r.get("test_at_best_val")}


# ---------- Stage 1 — pretrain sweep ----------
def stage1_configs():
    out = []
    for (ds, sb) in CELLS:
        for seed in SEEDS:
            for lr in LRS:
                # node_pred: fixed paper config (dropout=0.5, WD=5e-4 via -1 sentinel)
                out.append(dict(stage="pretrain", dataset=ds, sb=sb, task="node_pred",
                                seed=seed, lr=lr, dropout=0.5, weight_decay=-1.0))
                # link_pred: sweep dropout × WD
                for drop in LINK_DROPOUTS:
                    for wd in LINK_WDS:
                        out.append(dict(stage="pretrain", dataset=ds, sb=sb, task="link_pred",
                                        seed=seed, lr=lr, dropout=drop, weight_decay=wd))
    return out


def label_pretrain(c):
    return (f"p5pre_{c['dataset']}_{c['sb']}_{c['task']}"
            f"_seed{c['seed']}_lr{c['lr']}"
            f"_d{c['dropout']}_wd{c['weight_decay']}")


def run_pretrain(c, rows, done):
    label = label_pretrain(c)
    if label in done:
        return
    print(f"[P1] {label}", flush=True)
    log_file = LOG / f"{label}.log"
    cmd = base_cmd(c["dataset"], c["sb"], c["task"], c["seed"], c["lr"],
                   c["dropout"], c["weight_decay"])
    r = run(cmd, make_env(label), log_file)
    ckpt_path = CKPT / f"{label}.pt"
    if r["return_code"] == 0:
        save_ckpt(label, ckpt_path)
    row = dict(label=label, stage="pretrain", dataset=c["dataset"], sb=c["sb"], task=c["task"],
               seed=c["seed"], lr=c["lr"], dropout=c["dropout"], weight_decay=c["weight_decay"],
               adapt_mode="", pretrain_label="", **r)
    rows.append(row)
    flush(rows)


# ---------- Stage 2 — adapt sweep ----------
def pick_best_pretrain(rows, dataset, sb, task, seed):
    """Highest best_val across (lr, dropout, wd) for this (dataset, sb, task, seed)."""
    cands = [r for r in rows
             if r["stage"] == "pretrain" and r["dataset"] == dataset and r["sb"] == sb
             and r["task"] == task and int(r["seed"]) == seed
             and r.get("best_val") and float(r.get("best_val")) > 0
             and (CKPT / f"{r['label']}.pt").exists()]
    if not cands:
        return None
    cands.sort(key=lambda r: -float(r["best_val"]))
    return cands[0]


def run_adapt(pre_row, target, adapt_lr, adapt_mode, rows, done):
    ds = pre_row["dataset"]; sb = pre_row["sb"]; seed = int(pre_row["seed"])
    label = (f"p5adp_{ds}_{sb}"
             f"_from-{pre_row['task']}_to-{target}"
             f"_seed{seed}_alr{adapt_lr}_mode{adapt_mode}")
    if label in done:
        return
    print(f"[P2] {label} (pretrain={pre_row['label']})", flush=True)
    log_file = LOG / f"{label}.log"
    cmd = base_cmd(ds, sb, target, seed, adapt_lr,
                   dropout=0.5 if target == "node_pred" else 0.0,
                   wd=-1.0)  # use paper default WD rule
    cmd += ["--pretrained_path", str(CKPT / f"{pre_row['label']}.pt"),
            "--adapt_mode", adapt_mode]
    r = run(cmd, make_env(label), log_file)
    row = dict(label=label, stage="adapt", dataset=ds, sb=sb, task=target,
               seed=seed, lr=adapt_lr, dropout=0.5 if target == "node_pred" else 0.0,
               weight_decay=-1.0, adapt_mode=adapt_mode,
               pretrain_label=pre_row["label"], **r)
    rows.append(row)
    flush(rows)


def main():
    rows = load_existing()
    done = done_labels(rows)
    print(f"Resuming with {len(done)} labels already done", flush=True)

    # Stage 1
    s1 = stage1_configs()
    print(f"Stage 1: {len(s1)} pretrain runs", flush=True)
    for i, c in enumerate(s1):
        run_pretrain(c, rows, done)
        done = done_labels(rows)
        if i % 10 == 0:
            print(f"  Stage 1 progress: {i+1}/{len(s1)}", flush=True)

    # Stage 2
    print("Stage 2: adapt sweep", flush=True)
    adapt_count = 0
    for (ds, sb) in CELLS:
        for seed in SEEDS:
            for source, target in [("link_pred", "node_pred"), ("node_pred", "link_pred")]:
                pre = pick_best_pretrain(rows, ds, sb, source, seed)
                if pre is None:
                    print(f"  SKIP {ds}/{sb}/seed{seed}/{source}->{target} — no pretrain ckpt", flush=True)
                    continue
                for alr in LRS:
                    for mode in ADAPT_MODES:
                        run_adapt(pre, target, alr, mode, rows, done)
                        done = done_labels(rows)
                        adapt_count += 1
    print(f"Stage 2: {adapt_count} adapt runs done", flush=True)
    print(f"ALL DONE — {len(rows)} rows -> {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
