#!/usr/bin/env python3
"""
converge_all.py

One-command runner for all DomainNet pairs and target adaptation experiments.
Runs:
  1. 6 baseline convergence runs directly on target domains.
  2. 15 source pair pretraining runs (DomainNet pairs).
  3. 60 target domain adaptation runs.

Usage:
    python converge_all.py
"""

import itertools
import subprocess
import sys
from pathlib import Path

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
PYTHON = sys.executable

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

print("=" * 70)
print("Starting full DomainNet convergence suite")
print(f"Python interpreter: {PYTHON}")
print("=" * 70, flush=True)

def run_and_stream(cmd, log_file):
    print(f"\n>>> Running: {' '.join(str(c) for c in cmd)}", flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"\n--- Started: {' '.join(str(c) for c in cmd)} ---\n")
        f.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        proc.wait()
        return proc.returncode


# 1. Baseline convergence runs on each target domain
for t in DOMAINS:
    out_json = Path(f"results/converge_none_to-{t}.json")
    if out_json.exists():
        print(f"[SKIP] Baseline on {t} already completed: {out_json}")
        continue

    print(f"\n[RUN] Baseline convergence on target: {t}")
    cmd = [PYTHON, "-u", "converge.py", "--target", t]
    log_file = Path(f"logs/converge_none_to-{t}.log")
    rc = run_and_stream(cmd, log_file)
    if rc != 0:
        print(f"[WARNING] Baseline on {t} exited with code {rc}. See {log_file}")

# 2. Source pairs pretraining and target domain adaptation
pairs = list(itertools.combinations(DOMAINS, 2))
print(f"\nProcessing {len(pairs)} source pairs...")

for a, b in pairs:
    m = f"ft_dinov3_{a}+{b}_pc50_s0"
    model_path = Path(f"models/{m}.pt")

    # Step 2a: Train source pair model if not already present
    if model_path.exists():
        print(f"[SKIP] Pair checkpoint exists: {model_path}")
    else:
        print(f"\n[RUN] Pre-training pair model {a} + {b} -> {m}")
        cmd = [
            PYTHON, "-u", "finetune.py",
            "--source", a, b,
            "--targets", a, b,
            "--epochs", "5",
        ]
        log_file = Path(f"logs/{m}.log")
        rc = run_and_stream(cmd, log_file)
        if rc != 0:
            print(f"[ERROR] Failed to train {m}. See {log_file}")
            continue

    # Step 2b: Adapt to remaining 4 target domains
    for t in DOMAINS:
        if t == a or t == b:
            continue

        out_json = Path(f"results/converge_{m}_to-{t}.json")
        if out_json.exists():
            print(f"[SKIP] Adaptation {m} -> {t} already completed: {out_json}")
            continue

        print(f"[RUN] Adapting {m} -> target: {t}")
        cmd = [PYTHON, "-u", "converge.py", "--init", m, "--target", t]
        log_file = Path(f"logs/converge_{m}_to-{t}.log")
        rc = run_and_stream(cmd, log_file)
        if rc != 0:
            print(f"[WARNING] Adaptation {m} -> {t} exited with code {rc}. See {log_file}")

print("\n" + "=" * 70)
print("All experiments completed!")
print("=" * 70)
