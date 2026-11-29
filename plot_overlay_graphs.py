#!/usr/bin/env python3
"""
plot_overlay_graphs.py

Generates overlaid graphs comparing distance metrics and time to convergence:
1. all_methods_overlaid_convergence_vs_distance.png:
   Overlays all 4 adaptation methods (Fine-Tuning, MAML, KD, Weight Averaging)
   on a single plot: Domain Distance (OTDD) vs Steps to Converge.
2. distance_metrics_overlaid_vs_convergence.png:
   Overlays the various distance metrics (Joint OTDD, Mean OTDD, Min OTDD, Max OTDD, Harmonic OTDD)
   against Steps to Converge.
3. distance_metrics_by_method_overlaid.png:
   Side-by-side or combined comparative view.

Axes are tightly and naturally scaled around data bounds (NOT starting at 0).
"""

import argparse
from pathlib import Path
import time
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


def plot_methods_overlaid(df: pd.DataFrame, out_path: Path, dpi: int = 250):
    """Overlays all 4 adaptation methods on a single plot: Distance vs Stop Step."""
    fig, ax = plt.subplots(figsize=(10.5, 7.5))

    # Color-blind safe Okabe-Ito palette with redundant shape & line-style encoding
    configs = [
        ("fine-tuning", "Fine-Tuning", "#0072B2", "o", "-", 0.70),           # Blue
        ("kd-erm", "Knowledge Distillation (KD)", "#E69F00", "D", "--", 0.70),# Orange
        ("weight_averaging", "Weight Averaging", "#009E73", "^", "-.", 0.70), # Bluish Green / Teal
        ("maml", "MAML", "#CC79A7", "s", ":", 0.65),                         # Reddish Purple
    ]

    all_x = df["joint_otdd"].values
    all_y = df["stop_step"].values

    x_seq = np.linspace(all_x.min(), all_x.max(), 150)

    for method_key, label, color, marker, linestyle, alpha in configs:
        sub = df[df["method"] == method_key].copy()
        x = sub["joint_otdd"].values
        y = sub["stop_step"].values

        # Scatter
        ax.scatter(
            x, y,
            color=color,
            marker=marker,
            alpha=alpha,
            s=65,
            edgecolors="black",
            linewidth=0.6,
            zorder=3,
        )

        # Regression line
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        y_pred = slope * x_seq + intercept

        # 95% Confidence Interval band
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
            linestyle=linestyle,
            linewidth=2.6,
            label=f"{label} (r = {r_val:.2f}, {p_str})",
            zorder=4,
        )
        ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.10, zorder=2)

    # Tight scaling: axes NOT starting at 0
    x_pad = (all_x.max() - all_x.min()) * 0.06
    y_pad = (all_y.max() - all_y.min()) * 0.08
    ax.set_xlim(all_x.min() - x_pad, all_x.max() + x_pad)
    ax.set_ylim(all_y.min() - y_pad, all_y.max() + y_pad)

    ax.set_xlabel("Domain Distance (Joint OTDD)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_ylabel("Time to Converge (Early Stopping Steps)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_title("Time to Converge vs. Domain Distance: Overlaid Adaptation Methods", fontsize=14.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=11, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved overlaid methods plot to: {out_path}")


def plot_distance_metrics_overlaid(df: pd.DataFrame, out_path: Path, dpi: int = 250):
    """Overlays the various distance metrics against time to convergence."""
    fig, ax = plt.subplots(figsize=(10.5, 7.5))

    # Color-blind safe Okabe-Ito palette with distinct markers and linestyles
    metric_configs = [
        ("joint_otdd", "Joint OTDD", "#0072B2", "o", "-"),          # Blue
        ("mean_otdd", "Mean OTDD", "#E69F00", "s", "--"),           # Orange
        ("min_otdd", "Min Source OTDD", "#009E73", "^", "-."),      # Bluish Green
        ("max_otdd", "Max Source OTDD", "#D55E00", "v", ":"),       # Vermilion
        ("harmonic_otdd", "Harmonic Mean OTDD", "#CC79A7", "D", (0, (3, 1, 1, 1))), # Reddish Purple
    ]

    # For a clean representation across all pairs, aggregate stop_step across methods for each pair-target
    pair_avg = df.groupby(["pair_label", "target"]).agg({
        "joint_otdd": "first",
        "mean_otdd": "first",
        "min_otdd": "first",
        "max_otdd": "first",
        "harmonic_otdd": "first",
        "stop_step": "mean",  # mean convergence steps across methods
    }).reset_index()

    y = pair_avg["stop_step"].values

    all_dists = np.concatenate([pair_avg[col].values for col, _, _, _, _ in metric_configs])
    d_min, d_max = all_dists.min(), all_dists.max()

    for col, label, color, marker, linestyle in metric_configs:
        x = pair_avg[col].values

        # Scatter
        ax.scatter(
            x, y,
            color=color,
            marker=marker,
            alpha=0.65,
            s=60,
            edgecolors="black",
            linewidth=0.5,
            zorder=3,
        )

        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        x_seq = np.linspace(x.min(), x.max(), 100)
        y_pred = slope * x_seq + intercept

        # 95% Confidence Interval band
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
            linestyle=linestyle,
            linewidth=2.4,
            label=f"{label} (r = {r_val:.2f}, {p_str})",
            zorder=4,
        )
        ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.08, zorder=2)

    # Tight scaling around data range (not starting at 0)
    x_pad = (d_max - d_min) * 0.05
    y_pad = (y.max() - y.min()) * 0.08
    ax.set_xlim(d_min - x_pad, d_max + x_pad)
    ax.set_ylim(y.min() - y_pad, y.max() + y_pad)

    ax.set_xlabel("Domain Distance Metric (OTDD)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_ylabel("Mean Steps to Converge (Early Stopping)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_title("Time to Converge vs. Various Domain Distance Metrics (Overlaid)", fontsize=14.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved overlaid distance metrics plot to: {out_path}")


def plot_single_method_distance_metrics_overlaid(df: pd.DataFrame, method: str, title: str, out_path: Path, dpi: int = 250):
    """Overlays the various distance metrics against time to convergence for a specific method."""
    fig, ax = plt.subplots(figsize=(10.5, 7.5))

    # Color-blind safe Okabe-Ito palette with distinct markers and linestyles
    metric_configs = [
        ("joint_otdd", "Joint OTDD", "#0072B2", "o", "-"),          # Blue
        ("mean_otdd", "Mean OTDD", "#E69F00", "s", "--"),           # Orange
        ("min_otdd", "Min Source OTDD", "#009E73", "^", "-."),      # Bluish Green
        ("max_otdd", "Max Source OTDD", "#D55E00", "v", ":"),       # Vermilion
        ("harmonic_otdd", "Harmonic Mean OTDD", "#CC79A7", "D", (0, (3, 1, 1, 1))), # Reddish Purple
    ]

    sub = df[df["method"] == method].copy()
    y = sub["stop_step"].values

    all_dists = np.concatenate([sub[col].values for col, _, _, _, _ in metric_configs])
    d_min, d_max = all_dists.min(), all_dists.max()

    for col, label, color, marker, linestyle in metric_configs:
        x = sub[col].values

        ax.scatter(
            x, y,
            color=color,
            marker=marker,
            alpha=0.65,
            s=60,
            edgecolors="black",
            linewidth=0.5,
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
            linestyle=linestyle,
            linewidth=2.4,
            label=f"{label} (r = {r_val:.2f}, {p_str})",
            zorder=4,
        )
        ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.08, zorder=2)

    x_pad = (d_max - d_min) * 0.05
    y_pad = (y.max() - y.min()) * 0.08
    ax.set_xlim(d_min - x_pad, d_max + x_pad)
    ax.set_ylim(y.min() - y_pad, y.max() + y_pad)

    ax.set_xlabel("Domain Distance Metric (OTDD)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_title(f"{title}: Time to Converge vs. Various Domain Distance Metrics (Overlaid)", fontsize=14, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved overlaid {title} distance metrics plot to: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("results/all_methods_distances_and_convergence.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/early_stop"))
    p.add_argument("--dpi", type=int, default=250)
    args = p.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Input file not found: {args.csv}")

    df = pd.read_csv(args.csv)

    # 1. Overlay of all adaptation methods against Domain Distance
    methods_plot_path = args.out_dir / "all_methods_overlaid_convergence_vs_distance.png"
    plot_methods_overlaid(df, methods_plot_path, args.dpi)

    # 2. Overlay of various distance metrics against Time to Converge
    dists_plot_path = args.out_dir / "various_distances_overlaid_vs_convergence.png"
    plot_distance_metrics_overlaid(df, dists_plot_path, args.dpi)

    # 3. Overlay of various distance metrics for Fine-Tuning specifically
    ft_dists_plot_path = args.out_dir / "ft_various_distances_overlaid_vs_convergence.png"
    plot_single_method_distance_metrics_overlaid(df, "fine-tuning", "Fine-Tuning", ft_dists_plot_path, args.dpi)


if __name__ == "__main__":
    main()
