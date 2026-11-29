#!/usr/bin/env python3
"""
correlate_and_plot_kd.py

Extracts Knowledge Distillation (KD) early stopping convergence steps,
merges with the precomputed OTDD pair distances, and produces:
1. CSV: results/kd_distances_with_convergence.csv
2. Plot: results/early_stop/kd_convergence_vs_distance.png

Axes are scaled tightly and naturally around the data bounds (NOT starting at 0).
"""

import argparse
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


def load_kd_data(kd_csv_path: Path, kd_runs_dir: Path) -> pd.DataFrame:
    """Load KD early-stopping convergence data from CSV or JSON runs."""
    if kd_csv_path.exists():
        print(f"Loading KD summary from {kd_csv_path}...")
        df = pd.read_csv(kd_csv_path)
        # Normalize pair label
        df["pair_label"] = df.apply(
            lambda r: "+".join(sorted([str(r["source_a"]).strip(), str(r["source_b"]).strip()])),
            axis=1,
        )
        df["stop_step"] = df["stopped_at"].astype(int)
        df["step_to_95"] = df["converged_at"].astype(int)
        df["peak_accuracy"] = df["plateau_acc"].astype(float)
        df["method"] = "kd-erm"
        return df[["pair_label", "target", "stop_step", "step_to_95", "peak_accuracy", "method"]]

    if kd_runs_dir.exists():
        print(f"Loading KD runs from directory {kd_runs_dir}...")
        import json
        rows = []
        for p in kd_runs_dir.glob("*.json"):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            target = d.get("args", {}).get("target") or d.get("target")
            name = d.get("name", "")
            # extract sources from name, e.g. kd-vitb_dinov3_src-clipart+infograph_T4_w0.5_s0
            if "src-" in name:
                src_part = name.split("src-")[1].split("_")[0]
                sources = sorted(src_part.split("+"))
                pair_label = "+".join(sources)
            else:
                continue
            rows.append({
                "pair_label": pair_label,
                "target": target,
                "stop_step": int(d["stopped_at"]),
                "step_to_95": int(d["converged_at"]),
                "peak_accuracy": float(d["plateau"]),
                "method": "kd-erm",
            })
        return pd.DataFrame(rows)

    raise FileNotFoundError(f"Neither {kd_csv_path} nor {kd_runs_dir} found.")


def plot_kd_convergence(df: pd.DataFrame, out_path: Path, dpi: int = 250):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    x = df["joint_otdd"].values
    y = df["stop_step"].values

    color = "#2ca02c"  # KD forest green
    marker = "D"

    ax.scatter(
        x, y,
        color=color,
        marker=marker,
        alpha=0.75,
        s=75,
        edgecolors="black",
        linewidth=0.7,
        label=f"KD runs (N={len(x)})",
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
    ax.set_title("Knowledge Distillation (KD): Time to Converge vs. Domain Distance", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved KD plot to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distances", type=Path, default=Path("results/pair_distances.csv"))
    parser.add_argument("--kd-csv", type=Path, default=Path("kd_results/converge_kd.csv"))
    parser.add_argument("--kd-runs", type=Path, default=Path("kd_results/converge_runs"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/kd_distances_with_convergence.csv"))
    parser.add_argument("--out-plot", type=Path, default=Path("results/early_stop/kd_convergence_vs_distance.png"))
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args()

    if not args.distances.exists():
        raise FileNotFoundError(f"Distances file not found: {args.distances}")

    dist_df = pd.read_csv(args.distances)
    kd_df = load_kd_data(args.kd_csv, args.kd_runs)

    merged = pd.merge(dist_df, kd_df, on=["pair_label", "target"])
    print(f"Merged {len(merged)} KD runs with OTDD distances.")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_csv, index=False)
    print(f"Saved merged dataset to: {args.out_csv}")

    plot_kd_convergence(merged, args.out_plot, args.dpi)


if __name__ == "__main__":
    main()
