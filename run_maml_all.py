#!/usr/bin/env python3
"""
run_maml_all.py

Orchestrates MAML meta-learning and target domain fine-tuning across all DomainNet pairs.
Supports customizable backbones (default: resnet18).

Usage:
    python run_maml_all.py [--backbone resnet18] [--pairs clipart+painting ...]
"""

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

from common import DOMAINS

PYTHON = sys.executable


def parse_args():
    p = argparse.ArgumentParser(description="Run MAML on all DomainNet source pairs and adapt to target domains.")
    p.add_argument("--backbone", default="resnet18", help="Backbone architecture (default: resnet18)")
    p.add_argument("--pairs", nargs="+", default=None, help="Subset of source pairs (e.g. clipart+infograph painting+real)")
    p.add_argument("--n-way", type=int, default=5)
    p.add_argument("--k-shot", type=int, default=5)
    p.add_argument("--q-query", type=int, default=5)
    p.add_argument("--episodes", type=int, default=550)
    p.add_argument("--meta-lr", type=float, default=1e-6)
    p.add_argument("--inner-lr", type=float, default=1e-3)
    p.add_argument("--inner-steps", type=int, default=1)
    p.add_argument("--meta-batch", type=int, default=4)
    p.add_argument("--meta-per-class", type=int, default=50, help="Images per class for meta-training on joined domains (default: 50)")
    p.add_argument("--per-class", type=int, default=50, help="Images per class for target adaptation fine-tuning (default: 50)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrained", action="store_true", default=False, help="Use pretrained weights (default: False)")
    return p.parse_args()


def load_checkpoint(checkpoint_path: Path):
    if not checkpoint_path.exists():
        return []
    try:
        with checkpoint_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_checkpoint(results, checkpoint_path: Path):
    checkpoint_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def save_results(results, result_dir: Path, backbone: str):
    json_path = result_dir / f"maml_all_pairs_results_{backbone}.json"
    csv_path = result_dir / f"maml_all_pairs_results_{backbone}.csv"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Also write standard all_pairs_results.json and all_pairs_results.csv
    # matching the exact schema from maml-learn (source_1, source_2, target, initial_accuracy, final_accuracy, improvement)
    standard_records = [
        {
            "source_1": r["source_1"],
            "source_2": r["source_2"],
            "target": r["target"],
            "initial_accuracy": r["initial_accuracy"],
            "final_accuracy": r["final_accuracy"],
            "improvement": round(r["final_accuracy"] - r["initial_accuracy"], 6),
        }
        for r in results
    ]
    (result_dir / "all_pairs_results.json").write_text(json.dumps(standard_records, indent=2), encoding="utf-8")
    if standard_records:
        with (result_dir / "all_pairs_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=standard_records[0].keys())
            writer.writeheader()
            writer.writerows(standard_records)


def experiment_completed(results, source1, source2, target):
    return any(
        r.get("source_1") == source1
        and r.get("source_2") == source2
        and r.get("target") == target
        for r in results
    )


def run_command(command, log_file: Path = None, expected_output: Path = None):
    print("\nRunning:", " ".join(command), flush=True)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"\n--- Started: {' '.join(command)} ---\n")
            f.flush()
            proc = subprocess.Popen(
                command,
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
            if proc.returncode != 0:
                if expected_output and expected_output.exists() and expected_output.stat().st_size > 0:
                    print(
                        f"\n[WARNING] Process returned non-zero exit code {proc.returncode}, "
                        f"but expected output file {expected_output} exists and is non-empty. "
                        f"Treating as successful completion (likely Windows CUDA shutdown code).",
                        flush=True,
                    )
                    return
                raise subprocess.CalledProcessError(proc.returncode, command)
    else:
        subprocess.run(command, check=True)


def main():
    args = parse_args()

    model_dir = Path("models")
    result_dir = Path("results")
    log_dir = Path("logs")
    model_dir.mkdir(exist_ok=True)
    result_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    tag = f"{args.backbone}_pretrained" if args.pretrained else args.backbone
    checkpoint_path = result_dir / f"maml_all_pairs_checkpoint_{tag}.json"

    if args.pairs:
        target_pairs = []
        for p_str in args.pairs:
            parts = p_str.replace("_", "+").split("+")
            if len(parts) == 2:
                target_pairs.append((parts[0], parts[1]))
        pairs = target_pairs
    else:
        pairs = list(itertools.combinations(DOMAINS, 2))

    all_results = load_checkpoint(checkpoint_path)
    completed = len(all_results)
    total = len(pairs) * 4

    print("=" * 70)
    print(f"MAML Experiment Suite for Backbone: {args.backbone} (Pretrained: {args.pretrained}, Tag: {tag})")
    print(f"Meta-training per-class: {args.meta_per_class} | Target adaptation per-class: {args.per_class}")
    print(f"Total source pairs: {len(pairs)} | Total target adaptations: {total}")
    print(f"Previously completed: {completed} | Remaining: {total - completed}")
    print("=" * 70, flush=True)

    for pair_idx, (source1, source2) in enumerate(pairs, 1):
        experiment = f"{source1}_{source2}"
        maml_output_stem = f"maml_{experiment}_{tag}"
        maml_checkpoint = model_dir / f"{maml_output_stem}.pt"

        print("\n" + "=" * 70)
        print(f"PAIR {pair_idx}/{len(pairs)}: {source1} + {source2} (Backbone: {args.backbone}, Pretrained: {args.pretrained})")
        print("=" * 70, flush=True)

        # 1. Train MAML initialization if checkpoint does not exist
        if not maml_checkpoint.exists():
            print(f"\nTraining MAML meta-model for {experiment}...")
            cmd = [
                PYTHON, "-u", "maml_domainnet.py",
                "--backbone", args.backbone,
                "--domains", source1, source2,
                "--n-way", str(args.n_way),
                "--k-shot", str(args.k_shot),
                "--q-query", str(args.q_query),
                "--episodes", str(args.episodes),
                "--meta-lr", str(args.meta_lr),
                "--inner-lr", str(args.inner_lr),
                "--inner-steps", str(args.inner_steps),
                "--meta-batch", str(args.meta_batch),
                "--per-class", str(args.meta_per_class),
                "--seed", str(args.seed),
                "--output", maml_output_stem,
            ]
            if args.pretrained:
                cmd.append("--pretrained")
            log_file = log_dir / f"{maml_output_stem}.log"
            run_command(cmd, log_file, expected_output=maml_checkpoint)
        else:
            print(f"[SKIP] Using existing MAML checkpoint: {maml_checkpoint}")

        if not maml_checkpoint.exists():
            raise FileNotFoundError(f"Missing expected checkpoint: {maml_checkpoint}")

        # 2. Fine-tune on each remaining 4 target domains
        targets = [d for d in DOMAINS if d not in (source1, source2)]
        for target_idx, target in enumerate(targets, 1):
            result_name = f"maml_ft_{experiment}_{target}_{tag}_pc{args.per_class}_s{args.seed}"
            result_path = result_dir / f"{result_name}.json"

            if experiment_completed(all_results, source1, source2, target) and result_path.exists():
                print(f"[SKIP] Completed adaptation: {experiment} -> {target}")
                continue

            print("\n" + "-" * 60)
            print(f"Fine-tuning {experiment} on {target} ({target_idx}/4)")
            print("-" * 60, flush=True)

            cmd = [
                PYTHON, "-u", "finetune_maml.py",
                "--backbone", args.backbone,
                "--tag", tag,
                "--maml-checkpoint", str(maml_checkpoint),
                "--targets", target,
                "--per-class", str(args.per_class),
                "--epochs", str(args.epochs),
                "--eval-every", str(args.eval_every),
                "--lr", str(args.lr),
                "--head-lr", str(args.head_lr),
                "--seed", str(args.seed),
                "--experiment", experiment,
            ]
            log_file = log_dir / f"{result_name}.log"
            run_command(cmd, log_file, expected_output=result_path)

            if not result_path.exists():
                raise FileNotFoundError(f"Expected result file not found: {result_path}")

            result_data = json.loads(result_path.read_text(encoding="utf-8"))
            record = {
                "backbone": tag,
                "source_1": source1,
                "source_2": source2,
                "target": target,
                "initial_accuracy": result_data["initial_accuracy"],
                "final_accuracy": result_data["final_accuracy"],
                "peak_accuracy": result_data.get("peak_accuracy", result_data["final_accuracy"]),
                "converged_at_step": result_data.get("converged_at_step"),
                "improvement": result_data["final_accuracy"] - result_data["initial_accuracy"],
            }

            all_results.append(record)
            save_checkpoint(all_results, checkpoint_path)
            save_results(all_results, result_dir, tag)

    print("\n" + "=" * 70)
    print(f"ALL MAML EXPERIMENTS COMPLETED FOR BACKBONE {tag}")
    print("=" * 70)
    save_checkpoint(all_results, checkpoint_path)
    save_results(all_results, result_dir, tag)


if __name__ == "__main__":
    main()
