#!/usr/bin/env python3
"""
correlate_and_plot_wa.py

Extracts Weight Averaging (WA) early stopping convergence steps,
merges with the precomputed OTDD pair distances, and produces:
1. CSV: results/wa_distances_with_convergence.csv
2. Plot: results/early_stop/weight_averaging_convergence_vs_distance.png

Axes are scaled tightly and naturally around the data bounds (NOT starting at 0).
"""

import argparse
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def safe_savefig(fig, path: Path, dpi: int = 250):
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            fig.savefig(str(path.resolve()), dpi=dpi)
            return
        except OSError as e:
            if attempt < 4:
                time.sleep(0.5)
            else:
                raise e


def load_wa_data(wa_csv_path: Path, wa_pairs_dir: Path) -> pd.DataFrame:
    """Load Weight Averaging early-stopping convergence data from CSV or JSON runs."""
    if wa_csv_path.exists():
        print(f"Loading WA summary from {wa_csv_path}...")
        df = pd.read_csv(wa_csv_path)
        df["pair_label"] = df["sources"].apply(
            lambda s: "+".join(sorted(str(s).strip().split("+")))
        )
        df["stop_step"] = df["total_steps"].astype(int)
        df["step_to_95"] = df["steps_to_95pct_best"].astype(int)
        df["peak_accuracy"] = df["best_accuracy"].astype(float)
        df["method"] = "weight_averaging"
        return df[["pair_label", "target", "stop_step", "step_to_95", "peak_accuracy", "method"]]

    if wa_pairs_dir.exists():
        print(f"Loading WA runs from directory {wa_pairs_dir}...")
        rows = []
        for p in wa_pairs_dir.glob("*/*/result.json"):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            sources = sorted(d["job"]["identity"]["sources"])
            pair_label = "+".join(sources)
            target = d["job"]["identity"]["target"]
            rows.append({
                "pair_label": pair_label,
                "target": target,
                "stop_step": int(d["steps"]),
                "step_to_95": int(d["converged_at"]),
                "peak_accuracy": float(d["best_accuracy"]),
                "method": "weight_averaging",
            })
        return pd.DataFrame(rows)

    raise FileNotFoundError(f"Neither {wa_csv_path} nor {wa_pairs_dir} found.")


def plot_wa_convergence(df: pd.DataFrame, out_path: Path, dpi: int = 250):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    x = df["joint_otdd"].values
    y = df["stop_step"].values

    color = "#9467bd"  # Royal purple
    marker = "^"

    ax.scatter(
        x, y,
        color=color,
        marker=marker,
        alpha=0.75,
        s=75,
        edgecolors="black",
        linewidth=0.7,
        label=f"Weight Averaging runs (N={len(x)})",
        zorder=3,
    )

    slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
    x_seq = np.linspace(x.min(), x.max(), 100)
    y_pred = slope * x_seq + intercept

    n = len(x)
    dof = n - 2
    t_crit = stats.t.ppf(0.975, dof)
    residuals = y - (slope * x + intercept)
    s_err = np.sqrt(np.sum(residuals ** 2) / dof)
    ci = t_crit * s_err * np.sqrt(1.0 / n + (x_seq - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2))

    p_str = f"p = {p_val:.3g}" if p_val >= 0.001 else "p < 0.001"
    ax.plot(
        x_seq, y_pred,
        color=color,
        linewidth=2.4,
        label=f"Linear fit (r = {r_val:.2f}, {p_str})",
        zorder=4,
    )
    ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.15, zorder=2)

    # Tight scaling: axes NOT starting at 0
    x_pad = (x.max() - x.min()) * 0.06
    y_pad = (y.max() - y.min()) * 0.08
    ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
    ax.set_ylim(y.min() - y_pad, y.max() + y_pad)

    ax.set_xlabel("Domain Distance (OTDD)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title("Weight Averaging: Time to Converge vs. Domain Distance", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved Weight Averaging plot to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distances", type=Path, default=Path("results/pair_distances.csv"))
    parser.add_argument("--wa-csv", type=Path, default=Path("results/dinov3/aligned_pair_convergence.csv"))
    parser.add_argument("--wa-pairs", type=Path, default=Path("results/dinov3/pairs"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/wa_distances_with_convergence.csv"))
    parser.add_argument("--out-plot", type=Path, default=Path("results/early_stop/weight_averaging_convergence_vs_distance.png"))
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args()

    if not args.distances.exists():
        raise FileNotFoundError(f"Distances file not found: {args.distances}")

    dist_df = pd.read_csv(args.distances)
    wa_df = load_wa_data(args.wa_csv, args.wa_pairs)

    merged = pd.merge(dist_df, wa_df, on=["pair_label", "target"])
    print(f"Merged {len(merged)} WA runs with OTDD distances.")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_csv, index=False)
    print(f"Saved merged dataset to: {args.out_csv}")

    plot_wa_convergence(merged, args.out_plot, args.dpi)


if __name__ == "__main__":
    main()
