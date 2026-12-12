#!/usr/bin/env python3
"""
summary_stats.py

Computes and displays simple summary statistics from the JSON results for both
MAML and Fine-Tuning (FT) adaptation runs, including target-domain breakdowns,
overall aggregates, and direct comparative metrics.

Usage:
    python summary_stats.py
    python summary_stats.py --ft-dir results --maml-dir results/maml
    python summary_stats.py --save-csv results/maml_vs_ft_summary.csv
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate summary statistics from MAML and Fine-Tuning JSON result files."
    )
    parser.add_argument(
        "--ft-dir",
        type=Path,
        default=Path("results"),
        help="Path to fine-tuning results directory (default: results)",
    )
    parser.add_argument(
        "--maml-dir",
        type=Path,
        default=Path("results/maml"),
        help="Path to MAML results directory (default: results/maml)",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=Path("results/maml_vs_ft_summary.csv"),
        help="Path to export comparative summary statistics as CSV",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=Path("results/maml_vs_ft_summary.json"),
        help="Path to export comparative summary statistics as JSON",
    )
    parser.add_argument(
        "--ft-pattern",
        type=str,
        default="ft_*.json",
        help="Glob pattern for Fine-Tuning JSON files (default: ft_*.json)",
    )
    parser.add_argument(
        "--maml-pattern",
        type=str,
        default="maml_ft_*.json",
        help="Glob pattern for MAML JSON files (default: maml_ft_*.json)",
    )
    parser.add_argument(
        "--ft-name",
        type=str,
        default="Fine-Tuning (FT)",
        help="Display name for Fine-Tuning",
    )
    parser.add_argument(
        "--maml-name",
        type=str,
        default="MAML",
        help="Display name for MAML",
    )
    parser.add_argument(
        "--ignore-compiled",
        action="store_true",
        help="Ignore epochs_to_95_peak.json and scan matching JSON files directly",
    )
    return parser.parse_args()


def load_runs_from_dir(
    dir_path: Path,
    prefix_filter: Optional[str] = None,
    glob_pattern: str = "*.json",
    ignore_compiled: bool = False,
) -> List[Dict[str, Any]]:
    """
    Loads adaptation run data from a directory, checking:
    1. epochs_to_95_peak.json (if present and ignore_compiled is False)
    2. individual JSON files matching glob_pattern
    """
    if not dir_path.exists():
        return []

    # Check for compiled summary JSON first
    compiled_json = dir_path / "epochs_to_95_peak.json"
    if not ignore_compiled and compiled_json.exists():
        try:
            data = json.loads(compiled_json.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) > 0 and "target" in data[0]:
                return data
        except Exception:
            pass

    # Fallback to scanning individual per-pair JSONs
    runs = []
    for json_file in sorted(dir_path.glob(glob_pattern)):
        if json_file.name in ("epochs_to_95_peak.json", "all_pairs_results.json", "all_pairs_checkpoint.json"):
            continue
        if prefix_filter and not json_file.name.startswith(prefix_filter):
            continue

        try:
            d = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        # Check if valid adaptation run
        target = d.get("domain") or d.get("target")
        if target not in DOMAINS:
            continue

        args = d.get("args", {})
        exp = args.get("experiment", "")
        parts = exp.split("_") if "_" in exp else exp.split("+")
        if len(parts) == 2:
            s1, s2 = parts
        else:
            s1 = d.get("source_1", "unknown")
            s2 = d.get("source_2", "unknown")

        init_acc = d.get("initial_accuracy", 0.0)
        final_acc = d.get("final_accuracy", 0.0)
        peak_acc = d.get("peak_accuracy", final_acc)
        history = d.get("history", [])

        # Normalize accuracy to [0.0, 1.0] if > 1.0
        if init_acc > 1.0:
            init_acc /= 100.0
        if final_acc > 1.0:
            final_acc /= 100.0
        if peak_acc > 1.0:
            peak_acc /= 100.0

        thresh_95 = 0.95 * peak_acc
        steps_to_95 = d.get("converged_at_step")
        epochs_to_95 = None
        steps_per_ep = d.get("steps_per_epoch", 250)

        if history:
            for h in history:
                acc = h.get("test_accuracy", 0.0)
                if acc > 1.0:
                    acc /= 100.0
                if acc >= thresh_95:
                    if steps_to_95 is None:
                        steps_to_95 = h.get("step")
                    epochs_to_95 = h.get("epoch")
                    break
        elif d.get("curve"):
            for s, acc in d["curve"]:
                if acc > 1.0:
                    acc /= 100.0
                if acc >= thresh_95:
                    if steps_to_95 is None:
                        steps_to_95 = s
                    break

        if epochs_to_95 is None and steps_to_95 is not None and steps_per_ep:
            epochs_to_95 = steps_to_95 / steps_per_ep

        runs.append({
            "source_1": s1,
            "source_2": s2,
            "target": target,
            "initial_accuracy": init_acc,
            "peak_accuracy": peak_acc,
            "final_accuracy": final_acc,
            "total_improvement": peak_acc - init_acc,
            "steps_to_95_peak": float(steps_to_95) if steps_to_95 is not None else 0.0,
            "epochs_to_95_peak": float(epochs_to_95) if epochs_to_95 is not None else 0.0,
            "file": json_file.name,
        })

    return runs


def calc_stats(values: List[float]) -> Dict[str, float]:
    """
    Computes simple summary statistics: count, mean, std, median, min, max.
    """
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}

    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
    std_val = math.sqrt(variance)

    sorted_vals = sorted(values)
    if n % 2 == 1:
        median_val = sorted_vals[n // 2]
    else:
        median_val = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0

    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
    }


def summarize_dataset(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Computes summary stats grouped by target domain, plus an overall group.
    Metrics: initial_accuracy, peak_accuracy, final_accuracy, total_improvement,
             steps_to_95_peak, epochs_to_95_peak.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in runs:
        t = r.get("target")
        if t in groups:
            groups[t].append(r)

    metrics = [
        "initial_accuracy",
        "peak_accuracy",
        "final_accuracy",
        "total_improvement",
        "steps_to_95_peak",
        "epochs_to_95_peak",
    ]

    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for d in DOMAINS:
        out[d] = {}
        items = groups[d]
        for m in metrics:
            vals = [float(r[m]) for r in items if m in r and r[m] is not None]
            out[d][m] = calc_stats(vals)

    # Overall across all domains
    out["overall"] = {}
    for m in metrics:
        vals = [float(r[m]) for r in runs if m in r and r[m] is not None]
        out["overall"][m] = calc_stats(vals)

    return out


def print_single_summary(name: str, summary: Dict[str, Dict[str, Dict[str, float]]]):
    print(f"\n{'='*82}")
    print(f"  Summary Statistics: {name}")
    print(f"{'='*82}")

    header = f"{'Domain':<12} | {'Init Acc (Mean±Std)':<20} | {'Peak Acc (Mean±Std)':<20} | {'Steps to 95% (Mean±Std)':<24}"
    print(header)
    print("-" * len(header))

    for d in DOMAINS + ["overall"]:
        lbl = d.capitalize() if d != "overall" else "OVERALL"
        init_m = summary[d]["initial_accuracy"]["mean"] * 100
        init_s = summary[d]["initial_accuracy"]["std"] * 100
        peak_m = summary[d]["peak_accuracy"]["mean"] * 100
        peak_s = summary[d]["peak_accuracy"]["std"] * 100
        step_m = summary[d]["steps_to_95_peak"]["mean"]
        step_s = summary[d]["steps_to_95_peak"]["std"]
        ep_m = summary[d]["epochs_to_95_peak"]["mean"]

        if d == "overall":
            print("-" * len(header))

        print(
            f"{lbl:<12} | {init_m:5.1f}% ± {init_s:4.1f}%     | {peak_m:5.1f}% ± {peak_s:4.1f}%     | "
            f"{step_m:6.1f} ± {step_s:5.1f} ({ep_m:.1f} ep)"
        )


def print_comparison_table(
    ft_summary: Dict[str, Dict[str, Dict[str, float]]],
    maml_summary: Dict[str, Dict[str, Dict[str, float]]],
):
    print(f"\n{'='*102}")
    print(f"  Comparative Adaptation Performance: Fine-Tuning (FT) vs. MAML")
    print(f"{'='*102}")

    header = (
        f"{'Target Domain':<14} | "
        f"{'Init Acc (FT / MAML)':<23} | "
        f"{'Peak Acc (FT / MAML)':<23} | "
        f"{'Steps to 95% (FT / MAML)':<24} | "
        f"{'Speedup':<9}"
    )
    print(header)
    print("-" * len(header))

    for d in DOMAINS + ["overall"]:
        lbl = d.capitalize() if d != "overall" else "OVERALL"

        ft_init = ft_summary[d]["initial_accuracy"]["mean"] * 100
        maml_init = maml_summary[d]["initial_accuracy"]["mean"] * 100

        ft_peak = ft_summary[d]["peak_accuracy"]["mean"] * 100
        maml_peak = maml_summary[d]["peak_accuracy"]["mean"] * 100

        ft_steps = ft_summary[d]["steps_to_95_peak"]["mean"]
        maml_steps = maml_summary[d]["steps_to_95_peak"]["mean"]

        ft_ep = ft_summary[d]["epochs_to_95_peak"]["mean"]
        maml_ep = maml_summary[d]["epochs_to_95_peak"]["mean"]

        speedup = (maml_steps / ft_steps) if ft_steps > 0 else 1.0

        if d == "overall":
            print("-" * len(header))

        print(
            f"{lbl:<14} | "
            f"{ft_init:5.1f}% / {maml_init:4.1f}%       | "
            f"{ft_peak:5.1f}% / {maml_peak:5.1f}%       | "
            f"{ft_steps:5.0f} ({ft_ep:.1f}ep) / {maml_steps:5.0f} ({maml_ep:.1f}ep) | "
            f"{speedup:4.2f}x"
        )


def export_comparison_csv(
    csv_path: Path,
    ft_summary: Dict[str, Dict[str, Dict[str, float]]],
    maml_summary: Dict[str, Dict[str, Dict[str, float]]],
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "target_domain",
        "ft_init_acc_mean",
        "ft_init_acc_std",
        "maml_init_acc_mean",
        "maml_init_acc_std",
        "ft_peak_acc_mean",
        "ft_peak_acc_std",
        "maml_peak_acc_mean",
        "maml_peak_acc_std",
        "ft_steps_to_95_mean",
        "ft_steps_to_95_std",
        "maml_steps_to_95_mean",
        "maml_steps_to_95_std",
        "ft_epochs_to_95_mean",
        "maml_epochs_to_95_mean",
        "step_reduction_pct",
        "adaptation_speedup",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for d in DOMAINS + ["overall"]:
            ft_s = ft_summary[d]["steps_to_95_peak"]["mean"]
            maml_s = maml_summary[d]["steps_to_95_peak"]["mean"]
            reduct = ((maml_s - ft_s) / maml_s * 100.0) if maml_s > 0 else 0.0
            spd = (maml_s / ft_s) if ft_s > 0 else 1.0

            writer.writerow({
                "target_domain": d,
                "ft_init_acc_mean": round(ft_summary[d]["initial_accuracy"]["mean"], 4),
                "ft_init_acc_std": round(ft_summary[d]["initial_accuracy"]["std"], 4),
                "maml_init_acc_mean": round(maml_summary[d]["initial_accuracy"]["mean"], 4),
                "maml_init_acc_std": round(maml_summary[d]["initial_accuracy"]["std"], 4),
                "ft_peak_acc_mean": round(ft_summary[d]["peak_accuracy"]["mean"], 4),
                "ft_peak_acc_std": round(ft_summary[d]["peak_accuracy"]["std"], 4),
                "maml_peak_acc_mean": round(maml_summary[d]["peak_accuracy"]["mean"], 4),
                "maml_peak_acc_std": round(maml_summary[d]["peak_accuracy"]["std"], 4),
                "ft_steps_to_95_mean": round(ft_s, 1),
                "ft_steps_to_95_std": round(ft_summary[d]["steps_to_95_peak"]["std"], 1),
                "maml_steps_to_95_mean": round(maml_s, 1),
                "maml_steps_to_95_std": round(maml_summary[d]["steps_to_95_peak"]["std"], 1),
                "ft_epochs_to_95_mean": round(ft_summary[d]["epochs_to_95_peak"]["mean"], 2),
                "maml_epochs_to_95_mean": round(maml_summary[d]["epochs_to_95_peak"]["mean"], 2),
                "step_reduction_pct": round(reduct, 2),
                "adaptation_speedup": round(spd, 2),
            })


def main():
    args = parse_args()

    ft_runs = load_runs_from_dir(args.ft_dir, glob_pattern=args.ft_pattern, ignore_compiled=args.ignore_compiled)
    maml_runs = load_runs_from_dir(args.maml_dir, glob_pattern=args.maml_pattern, ignore_compiled=args.ignore_compiled)

    print(f"Loaded {len(ft_runs)} Fine-Tuning runs from: {args.ft_dir}")
    print(f"Loaded {len(maml_runs)} MAML runs from: {args.maml_dir}")

    if not ft_runs:
        print(f"Error: No Fine-Tuning runs found in {args.ft_dir}")
        sys.exit(1)
    if not maml_runs:
        print(f"Error: No MAML runs found in {args.maml_dir}")
        sys.exit(1)

    ft_summary = summarize_dataset(ft_runs)
    maml_summary = summarize_dataset(maml_runs)

    print_single_summary(args.ft_name, ft_summary)
    print_single_summary(args.maml_name, maml_summary)
    print_comparison_table(ft_summary, maml_summary)

    if args.save_csv:
        export_comparison_csv(args.save_csv, ft_summary, maml_summary)
        print(f"\nSaved CSV comparison summary to: {args.save_csv}")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        combined = {
            "fine_tuning": ft_summary,
            "maml": maml_summary,
        }
        args.save_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(f"Saved JSON comparison summary to: {args.save_json}")


if __name__ == "__main__":
    main()
