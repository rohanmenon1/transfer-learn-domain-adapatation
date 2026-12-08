#!/usr/bin/env python3
"""
converge_all.py

One-command runner for all DomainNet pairs and target adaptation experiments.
Runs:
  1. 6 baseline convergence runs directly on target domains.
  2. 15 source pair pretraining runs (DomainNet pairs).
  3. 60 target domain adaptation runs.

Usage:
    python converge_all.py [--backbone resnet18]
"""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
PYTHON = sys.executable


def parse_args():
    p = argparse.ArgumentParser(description="One-command runner for all DomainNet pairs and target adaptation experiments.")
    p.add_argument("--backbone", default="resnet18", help="Backbone architecture (default: resnet18)")
    p.add_argument("--pairs", nargs="+", default=None, help="Subset of source pairs (e.g. clipart+infograph painting+real)")
    p.add_argument("--skip-baseline", action="store_true", help="Skip baseline convergence runs")
    p.add_argument("--per-class", type=int, default=50, help="Samples per class for training (default: 50)")
    p.add_argument("--epochs", type=int, default=5, help="Epochs for pair pretraining (default: 5)")
    p.add_argument("--patience", type=float, default=2, help="Patience window in epochs for adaptation (default: 2)")
    return p.parse_args()


args = parse_args()
BACKBONE = args.backbone

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

print("=" * 70)
print(f"Starting DomainNet convergence suite with backbone: {BACKBONE}")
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
if not args.skip_baseline:
    for t in DOMAINS:
        base_tag = f"none_{BACKBONE}" if BACKBONE != "dinov3" else "none"
        out_json = Path(f"results/converge_{base_tag}_to-{t}.json")
        if out_json.exists():
            print(f"[SKIP] Baseline on {t} already completed: {out_json}")
            continue

        print(f"\n[RUN] Baseline convergence on target: {t} (backbone: {BACKBONE})")
        cmd = [PYTHON, "-u", "converge.py", "--backbone", BACKBONE, "--init", base_tag, "--target", t, "--per-class", str(args.per_class), "--patience", str(args.patience)]
        log_file = Path(f"logs/converge_{base_tag}_to-{t}.log")
        rc = run_and_stream(cmd, log_file)
        if rc != 0:
            print(f"[WARNING] Baseline on {t} exited with code {rc}. See {log_file}")

# 2. Source pairs pretraining and target domain adaptation
all_pairs = list(itertools.combinations(DOMAINS, 2))
if args.pairs:
    target_pairs = []
    for p_str in args.pairs:
        parts = p_str.replace("_", "+").split("+")
        if len(parts) == 2:
            target_pairs.append((parts[0], parts[1]))
    pairs = target_pairs
else:
    pairs = all_pairs

print(f"\nProcessing {len(pairs)} source pairs with backbone {BACKBONE}...")

for a, b in pairs:
    m = f"ft_{BACKBONE}_{a}+{b}_pc{args.per_class}_s0"
    model_path = Path(f"models/{m}.pt")

    # Step 2a: Train source pair model if not already present
    if model_path.exists():
        print(f"[SKIP] Pair checkpoint exists: {model_path}")
    else:
        print(f"\n[RUN] Pre-training pair model {a} + {b} -> {m}")
        cmd = [
            PYTHON, "-u", "finetune.py",
            "--backbone", BACKBONE,
            "--source", a, b,
            "--targets", a, b,
            "--per-class", str(args.per_class),
            "--epochs", str(args.epochs),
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

        print(f"\n[RUN] Adapting {m} -> target: {t}")
        cmd = [
            PYTHON, "-u", "converge.py",
            "--backbone", BACKBONE,
            "--init", m,
            "--target", t,
            "--per-class", str(args.per_class),
            "--patience", str(args.patience),
        ]
        log_file = Path(f"logs/converge_{m}_to-{t}.log")
        rc = run_and_stream(cmd, log_file)
        if rc != 0:
            print(f"[WARNING] Adaptation {m} -> {t} exited with code {rc}. See {log_file}")

print("\n" + "=" * 70)
print(f"All experiments for backbone {BACKBONE} completed!")
print("=" * 70)
