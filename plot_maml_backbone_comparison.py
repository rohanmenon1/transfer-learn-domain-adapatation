#!/usr/bin/env python3
"""
plot_maml_backbone_comparison.py

Generates direct comparison plots between DINOv3 MAML and Pretrained ResNet-18 MAML
(using the same early-stopping protocol and OTDD domain distance metrics):
1. maml_dinov3_vs_resnet18_pretrained_curves.png
2. maml_dinov3_vs_resnet18_pretrained_bars.png
3. maml_dinov3_vs_resnet18_pretrained_distance.png
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from simulate_early_termination import DOMAINS, load_and_transform_maml


def plot_backbone_curves(
    dino_runs: List[Dict[str, Any]],
    resnet_runs: List[Dict[str, Any]],
    out_path: Path,
    dpi: int = 200,
):
    """Plot 2x3 target adaptation dynamics comparing DINOv3 MAML vs Pretrained ResNet-18 MAML."""
    dino_by_tgt: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    res_by_tgt: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in dino_runs:
        dino_by_tgt[r["target"]].append(r)
    for r in resnet_runs:
        res_by_tgt[r["target"]].append(r)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True)
    fig.suptitle(
        "MAML Target Adaptation Dynamics: DINOv3 vs. Pretrained ResNet-18\n"
        "Solid lines show mean accuracy across 10 source pairs (shaded = min/max range) | Dashed vertical lines = mean convergence step",
        fontsize=13,
        y=0.985,
    )

    eval_grid = np.arange(0, 2701, 100)
    configs = [
        ("DINOv3 MAML", dino_by_tgt, "#0072B2"),
        ("Pretrained ResNet-18 MAML", res_by_tgt, "#CC79A7"),
    ]

    for idx, target in enumerate(DOMAINS):
        ax = axes[idx // 3, idx % 3]
        for label, by_tgt, color in configs:
            runs = by_tgt[target]
            if not runs:
                continue

            interp_matrix = []
            for r in runs:
                c = r["curve"]
                xs = [p[0] for p in c]
                ys = [p[1] for p in c]
                max_s = xs[-1]
                interp_matrix.append([np.interp(s, xs, ys) if s <= max_s else np.nan for s in eval_grid])

            arr = np.array(interp_matrix)
            means = np.nanmean(arr, axis=0)
            mins = np.nanmin(arr, axis=0)
            maxs = np.nanmax(arr, axis=0)
            mask = ~np.isnan(means)

            ax.plot(eval_grid[mask], means[mask], label=label, color=color, linewidth=2.4)
            ax.fill_between(eval_grid[mask], mins[mask], maxs[mask], color=color, alpha=0.18)

            mean_stop = np.mean([r["stop_step"] for r in runs])
            ax.axvline(mean_stop, color=color, linestyle="--", linewidth=1.3, alpha=0.85, label=f"{label} Stop (~{int(mean_stop)}s)")

            mean_step_95 = np.mean([r["step_to_95"] for r in runs])
            mean_acc_95 = 0.95 * np.mean([r["peak_acc"] for r in runs])
            ax.scatter([mean_step_95], [mean_acc_95], color=color, s=55, edgecolors="black", linewidth=1.0, zorder=7)

        ax.set_title(target.capitalize(), fontsize=12, pad=6, fontweight="bold")
        ax.set_ylabel("Monitoring accuracy (%)", fontsize=10.5)
        ax.set_xlabel("Optimizer steps", fontsize=10.5)
        ax.set_ylim(0, 90)
        ax.set_xlim(-60, 2800)
        ax.grid(True, linestyle="-", color="#eaeaea", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        leg_loc = "lower right" if target in ("quickdraw", "real") else "upper right"
        ax.legend(fontsize=7.8, loc=leg_loc, frameon=True, framealpha=0.9, edgecolor="#e0e0e0")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MAML backbone comparison curves to: {out_path}")


def plot_backbone_bars(
    dino_runs: List[Dict[str, Any]],
    resnet_runs: List[Dict[str, Any]],
    out_path: Path,
    dpi: int = 200,
    patience: float = 1.0,
):
    """Plot 1x3 bar chart comparing Peak Accuracy, Convergence Step, and Steps to 95% Peak."""
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 5.8))
    x = np.arange(len(DOMAINS))
    width = 0.36

    panels = [
        (ax0, "peak_acc", "Peak Accuracy (%)", "Peak Accuracy (%)"),
        (ax1, "stop_step", f"Convergence Step (Patience = {patience:g} Epoch)", "Optimizer Steps at Convergence"),
        (ax2, "step_to_95", "Steps to Reach >=95% Peak Accuracy", "Optimizer Steps to 95% Peak"),
    ]

    for ax, key, title, ylabel in panels:
        dino_vals = [np.mean([r[key] for r in dino_runs if r["target"] == d]) for d in DOMAINS]
        res_vals = [np.mean([r[key] for r in resnet_runs if r["target"] == d]) for d in DOMAINS]
        ax.bar(x - width / 2, dino_vals, width, label="DINOv3 MAML", color="#0072B2", alpha=0.88)
        ax.bar(x + width / 2, res_vals, width, label="Pretrained ResNet-18 MAML", color="#CC79A7", alpha=0.88)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([d.capitalize() for d in DOMAINS], fontsize=9.5)
        ax.set_ylim(0, max(dino_vals + res_vals) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        ax.legend(fontsize=9, loc="upper right")

    plt.suptitle("MAML Backbone Comparison: DINOv3 vs. Pretrained ResNet-18", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MAML backbone summary bars to: {out_path}")


def plot_backbone_distance(
    dino_runs: List[Dict[str, Any]],
    resnet_runs: List[Dict[str, Any]],
    dist_csv: Path,
    out_path: Path,
    dpi: int = 250,
):
    """Plot 1x2 side-by-side Convergence vs OTDD Distance for DINOv3 MAML vs Pretrained ResNet-18 MAML."""
    dist_df = pd.read_csv(dist_csv)
    dino_df = pd.merge(dist_df, pd.DataFrame(dino_runs), on=["pair_label", "target"])
    res_df = pd.merge(dist_df, pd.DataFrame(resnet_runs), on=["pair_label", "target"])

    all_x = np.concatenate([dino_df["joint_otdd"].values, res_df["joint_otdd"].values])
    all_y = np.concatenate([dino_df["stop_step"].values, res_df["stop_step"].values])
    xlim = (all_x.min() - (all_x.max() - all_x.min()) * 0.06, all_x.max() + (all_x.max() - all_x.min()) * 0.06)
    ylim = (all_y.min() - (all_y.max() - all_y.min()) * 0.08, all_y.max() + (all_y.max() - all_y.min()) * 0.08)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    configs = [
        (dino_df, "DINOv3 MAML", "#0072B2", "o", axes[0]),
        (res_df, "Pretrained ResNet-18 MAML", "#CC79A7", "s", axes[1]),
    ]

    for sub, title, color, marker, ax in configs:
        x = sub["joint_otdd"].values
        y = sub["stop_step"].values
        ax.scatter(x, y, color=color, marker=marker, alpha=0.75, s=70, edgecolors="black", linewidth=0.7, label=f"{title} runs (N={len(x)})", zorder=3)

        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        x_seq = np.linspace(x.min(), x.max(), 100)
        y_pred = slope * x_seq + intercept
        n = len(x)
        dof = n - 2
        t_crit = stats.t.ppf(0.975, dof)
        s_err = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / dof)
        ci = t_crit * s_err * np.sqrt(1.0 / n + (x_seq - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2))
        p_str = f"p = {p_val:.3g}" if p_val >= 0.001 else "p < 0.001"
        ax.plot(x_seq, y_pred, color=color, linewidth=2.4, label=f"Linear fit (r = {r_val:.2f}, {p_str})", zorder=4)
        ax.fill_between(x_seq, y_pred - ci, y_pred + ci, color=color, alpha=0.15, zorder=2)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Domain Distance (OTDD)", fontsize=12, fontweight="bold", labelpad=8)
        ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=12, fontweight="bold", labelpad=8)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.suptitle("MAML Time to Converge vs. Domain Distance: DINOv3 vs. Pretrained ResNet-18", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved MAML backbone distance plot to: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dinov3-dir", type=Path, default=Path("results/maml"))
    p.add_argument("--resnet-dir", type=Path, default=Path("results"))
    p.add_argument("--resnet-pattern", type=str, default="maml_ft_*_resnet18_pretrained_pc50_s0.json")
    p.add_argument("--dist-csv", type=Path, default=Path("results/pair_distances.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/maml_resnet18_pretrained/early_stop"))
    p.add_argument("--patience", type=float, default=1.0)
    p.add_argument("--min-gain", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    dino_runs = load_and_transform_maml(args.dinov3_dir, args.patience, args.min_gain, args.threshold, pattern="maml_ft_*_dinov3_pc50_s0.json")
    res_runs = load_and_transform_maml(args.resnet_dir, args.patience, args.min_gain, args.threshold, pattern=args.resnet_pattern)
    print(f"Loaded {len(dino_runs)} DINOv3 MAML runs and {len(res_runs)} Pretrained ResNet-18 MAML runs.")

    plot_backbone_curves(dino_runs, res_runs, args.out_dir / "maml_dinov3_vs_resnet18_pretrained_curves.png", args.dpi)
    plot_backbone_bars(dino_runs, res_runs, args.out_dir / "maml_dinov3_vs_resnet18_pretrained_bars.png", args.dpi, patience=args.patience)
    plot_backbone_distance(dino_runs, res_runs, args.dist_csv, args.out_dir / "maml_dinov3_vs_resnet18_pretrained_distance.png", max(args.dpi, 250))


if __name__ == "__main__":
    main()
