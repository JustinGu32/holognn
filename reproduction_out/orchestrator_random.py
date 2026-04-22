"""Random-breakings ablation sweep (holo models only).

Reuses orchestrator.py's run_combo machinery but:
  - drops the gcn baseline (no symmetry breaking → nothing to ablate)
  - passes --random_breakings to main_planetoid.py
  - writes to a sibling directory so results don't collide with the one-hot sweep
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from queue import Queue

# Redirect the shared module-level output paths *before* importing run_combo helpers.
HERE = Path(__file__).parent
RANDOM_OUT = HERE / "random_breakings"
for d in [
    RANDOM_OUT / "checkpoints",
    RANDOM_OUT / "logs",
    RANDOM_OUT / "wandb_runs",
]:
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
import orchestrator  # noqa: E402

orchestrator.OUT = RANDOM_OUT
orchestrator.CKPT = RANDOM_OUT / "checkpoints"
orchestrator.LOG = RANDOM_OUT / "logs"
orchestrator.WANDB_DIR = RANDOM_OUT / "wandb_runs"
orchestrator.SUMMARY = RANDOM_OUT / "summary.csv"


# Patch run_one to inject --random_breakings while leaving the rest of the
# command construction alone.
_original_run_one = orchestrator.run_one


def run_one_random(*args, **kwargs):
    os.environ["EXTRA_FLAGS"] = "--random_breakings"
    return _original_run_one(*args, **kwargs)


# We can't easily monkey-patch subprocess args from the outside, so instead
# we wrap main_planetoid by appending the flag via a wrapper command.
# Cleaner: rebuild run_one with the flag directly.
import csv
import re
import shutil
import subprocess
import time


def run_one(gpu_id, dataset, model, sb, seed, lr, task, pretrained_ckpt, label, ckpt_save=None):
    log_file = orchestrator.LOG / f"{label}.log"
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
        "--random_breakings",  # the only diff from orchestrator.run_one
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
    env["WANDB_DIR"] = str(orchestrator.WANDB_DIR)
    env["WANDB_RUN_ID"] = label

    t0 = time.time()
    with open(log_file, "w") as f:
        f.write(f"# CMD: {' '.join(cmd)}\n")
        f.write(f"# ENV: CUDA_VISIBLE_DEVICES={gpu_id}\n")
        f.flush()
        result = subprocess.run(
            cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=orchestrator.REPO,
        )
    dt = time.time() - t0

    log_text = log_file.read_text()
    tbv = re.findall(r"Test @ Best Val ([\d.]+)", log_text)
    test_at_bv = float(tbv[-1]) if tbv else None
    vals = re.findall(r"Val: ([\d.]+)", log_text)
    best_val = max(float(v) for v in vals) if vals else None

    if result.returncode == 0 and ckpt_save is not None:
        pattern = f"{model}-{task}.pt"
        cands = list(orchestrator.WANDB_DIR.glob(f"**/*{label}*/**/{pattern}"))
        if not cands:
            cands = sorted(
                orchestrator.WANDB_DIR.glob(f"**/{pattern}"),
                key=lambda p: p.stat().st_mtime,
            )[-1:]
        if cands:
            shutil.copy(cands[-1], ckpt_save)

    return {
        "label": label, "dataset": dataset, "model": model, "sb": sb,
        "seed": seed, "lr": lr, "task": task,
        "pretrain": "scratch" if pretrained_ckpt is None else Path(pretrained_ckpt).stem,
        "test_at_best_val": test_at_bv, "best_val": best_val,
        "return_code": result.returncode, "time_sec": round(dt, 1),
        "ckpt_saved": str(ckpt_save) if ckpt_save and ckpt_save.exists() else "",
    }


# Swap in the patched function.
orchestrator.run_one = run_one


# Holo models only — skip the gcn baseline.
MODELS = [
    ("holo", "power_method"),
    ("holo", "gnn"),
]


def main():
    gpus = [int(x) for x in os.environ.get("GPUS", "").split(",") if x.strip()]
    if not gpus:
        gpus = [1, 4]

    combos = [
        (d, m, sb, s, lr)
        for d in orchestrator.DATASETS
        for (m, sb) in MODELS
        for s in orchestrator.SEEDS
        for lr in orchestrator.LRS
    ]
    print(
        f"[random-breakings] combos: {len(combos)} (×4 runs = {4 * len(combos)}). GPUs: {gpus}",
        flush=True,
    )

    q: Queue = Queue()
    for c in combos:
        q.put(c)

    results_list: list[dict] = []
    lock = threading.Lock()
    threads = []
    for g in gpus:
        t = threading.Thread(
            target=orchestrator.worker, args=(g, q, results_list, lock), daemon=False
        )
        t.start()
        threads.append(t)

    q.join()
    for _ in gpus:
        q.put(None)
    for t in threads:
        t.join()

    print(f"ALL DONE — {len(results_list)} rows -> {orchestrator.SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
