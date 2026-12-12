#!/usr/bin/env python3
"""
correlate_distances.py

Merges results/pair_distances.csv with results/early_stop/early_stop_run_milestones.csv
to evaluate how well Optimal Transport Dataset Distance (OTDD) correlates with:
1. Initial zero-shot accuracy
2. Adaptation speed (steps to 95% peak)
3. Early stopping step
4. Peak adaptation accuracy
5. Total accuracy gain during adaptation
"""

import argparse
from pathlib import Path
import pandas as pd
from scipy import stats


def parse_args():
    p = argparse.ArgumentParser(description="Correlate OTDD distances with adaptation metrics.")
    p.add_argument("--dist-csv", type=Path, default=Path("results/pair_distances.csv"))
    p.add_argument("--milestones-csv", type=Path, default=Path("results/early_stop/early_stop_run_milestones.csv"))
    p.add_argument("--out-csv", type=Path, default=Path("results/distances_with_adaptation_metrics.csv"))
    return p.parse_args()


def main():
    args = parse_args()
    dist_path = args.dist_csv
    milestones_path = args.milestones_csv

    if not dist_path.exists():
        print(f"Error: {dist_path} does not exist.")
        return
    if not milestones_path.exists():
        print(f"Error: {milestones_path} does not exist.")
        return

    df_dist = pd.read_csv(dist_path)
    df_ms = pd.read_csv(milestones_path)

    merged = pd.merge(df_dist, df_ms, on=["pair_label", "target"])
    out_csv = args.out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"Saved merged dataset ({len(merged)} rows) to: {out_csv}\n")

    print("=" * 85)
    print(f"{'Method':<14} | {'Metric':<25} | {'Pearson r':<12} | {'p-value':<10} | {'Spearman rho':<12}")
    print("=" * 85)

    for method in ["fine-tuning", "maml"]:
        sub = merged[merged["method"] == method].copy()
        sub["acc_gain"] = sub["peak_acc"] - sub["init_acc"]

        metrics = [
            ("Initial Accuracy", "init_acc"),
            ("Peak Accuracy", "peak_acc"),
            ("Accuracy Gain (Peak-Init)", "acc_gain"),
            ("Steps to 95% Peak", "step_to_95"),
            ("Early Stopping Step", "stop_step"),
        ]

        for label, col in metrics:
            valid = sub.dropna(subset=["joint_otdd", col])
            x = valid["joint_otdd"]
            y = valid[col]
            r, p = stats.pearsonr(x, y)
            rho, p_rho = stats.spearmanr(x, y)
            print(f"{method:<14} | {label:<25} | {r:>11.3f} | {p:>9.4f} | {rho:>12.3f}")
        print("-" * 85)


if __name__ == "__main__":
    main()
