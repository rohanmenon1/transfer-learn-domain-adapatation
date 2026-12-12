#!/usr/bin/env python3
"""
plot_distance_vs_convergence.py

Generates properly scaled separate graphs for Fine-Tuning and MAML:
1. ft_convergence_vs_distance.png (Standalone Fine-Tuning plot)
2. maml_convergence_vs_distance.png (Standalone MAML plot)
3. ft_and_maml_convergence_vs_distance.png (1x2 side-by-side comparative figure)

Axes are tightly and naturally scaled to the data range (not starting at 0).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def plot_single_method(
    df: pd.DataFrame,
    method: str,
    title: str,
    color: str,
    marker: str,
    out_path: Path,
    dpi: int = 250,
):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sub = df[df["method"] == method].copy()
    x = sub["joint_otdd"].values
    y = sub["stop_step"].values

    # Scatter points
    ax.scatter(
        x, y,
        color=color,
        marker=marker,
        alpha=0.75,
        s=75,
        edgecolors="black",
        linewidth=0.7,
        label=f"{title} runs (N={len(x)})",
        zorder=3,
    )

    # Linear regression fit line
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
        linewidth=2.4,
        label=f"Linear fit (r = {r_val:.2f}, {p_str})",
        zorder=4,
    )
    ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.15, zorder=2)

    # Properly scale axes tightly around data range (do not start at 0)
    x_pad = (x.max() - x.min()) * 0.06
    y_pad = (y.max() - y.min()) * 0.08
    ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
    ax.set_ylim(y.min() - y_pad, y.max() + y_pad)

    ax.set_xlabel("Domain Distance (OTDD)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(f"{title}: Time to Converge vs. Domain Distance", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    fig.savefig(str(out_path.resolve()), dpi=dpi)
    plt.close(fig)
    print(f"Saved standalone plot to: {out_path}")


def plot_side_by_side(
    df: pd.DataFrame,
    out_path: Path,
    dpi: int = 250,
    ft_label: str = "Fine-Tuning",
    maml_label: str = "MAML",
    title_suffix: str = "",
):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    configs = [
        ("fine-tuning", ft_label, "#0072B2", "o", axes[0]),
        ("maml", maml_label, "#CC79A7", "s", axes[1]),
    ]

    all_x = df["joint_otdd"].values
    all_y = df["stop_step"].values
    x_pad = (all_x.max() - all_x.min()) * 0.06
    y_pad = (all_y.max() - all_y.min()) * 0.08
    xlim = (all_x.min() - x_pad, all_x.max() + x_pad)
    ylim = (all_y.min() - y_pad, all_y.max() + y_pad)

    for method, title, color, marker, ax in configs:
        sub = df[df["method"] == method].copy()
        x = sub["joint_otdd"].values
        y = sub["stop_step"].values

        ax.scatter(
            x, y,
            color=color,
            marker=marker,
            alpha=0.75,
            s=70,
            edgecolors="black",
            linewidth=0.7,
            label=f"{title} runs (N={len(x)})",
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

        # Consistent tight scale across both panels
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Domain Distance (OTDD)", fontsize=12, fontweight="bold", labelpad=8)
        ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=12, fontweight="bold", labelpad=8)
        ax.set_title(f"{title}", fontsize=14, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    suffix = f" ({title_suffix})" if title_suffix else ""
    plt.suptitle(f"Time to Converge vs. Domain Distance{suffix}", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(str(out_path.resolve()), dpi=dpi)
    plt.close(fig)
    print(f"Saved side-by-side plot to: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", type=Path, default=Path("results/distances_with_adaptation_metrics.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/early_stop"))
    p.add_argument("--ft-label", type=str, default="Fine-Tuning")
    p.add_argument("--maml-label", type=str, default="MAML")
    p.add_argument("--title-suffix", type=str, default="")
    p.add_argument("--dpi", type=int, default=250)
    args = p.parse_args()

    if not args.input_csv.exists():
        print(f"Error: {args.input_csv} not found.")
        return

    df = pd.read_csv(args.input_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standalone Fine-Tuning
    ft_path = args.out_dir / "ft_convergence_vs_distance.png"
    plot_single_method(df, "fine-tuning", args.ft_label, "#0072B2", "o", ft_path, args.dpi)

    # 2. Standalone MAML
    maml_path = args.out_dir / "maml_convergence_vs_distance.png"
    plot_single_method(df, "maml", args.maml_label, "#CC79A7", "s", maml_path, args.dpi)

    # 3. Side-by-side 1x2 comparative figure
    sbs_path = args.out_dir / "ft_and_maml_convergence_vs_distance.png"
    plot_side_by_side(df, sbs_path, args.dpi, ft_label=args.ft_label, maml_label=args.maml_label, title_suffix=args.title_suffix)


if __name__ == "__main__":
    main()
