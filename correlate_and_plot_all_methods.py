#!/usr/bin/env python3
"""
correlate_and_plot_all_methods.py

Unifies all 4 adaptation methods (Fine-Tuning, MAML, KD, Weight Averaging):
1. Loads precomputed OTDD pair distances (results/pair_distances.csv).
2. Brings in data for:
   - Fine-Tuning (results/distances_with_adaptation_metrics.csv or early_stop_run_milestones.csv)
   - MAML (results/distances_with_adaptation_metrics.csv or early_stop_run_milestones.csv)
   - KD (from origin/kd-erm git object or local kd_results/converge_kd.csv)
   - Weight Averaging (from origin/weight_averaging git object or local results/dinov3/aligned_pair_convergence.csv)
3. Outputs:
   - results/all_methods_distances_and_convergence.csv (240 rows: 60 runs x 4 methods)
   - Standalone plots in results/early_stop/:
     - ft_convergence_vs_distance.png
     - maml_convergence_vs_distance.png
     - kd_convergence_vs_distance.png
     - weight_averaging_convergence_vs_distance.png
     - all_methods_convergence_vs_distance.png (2x2 comparison grid)
Axes are scaled tightly and naturally around the data bounds (NOT starting at 0).
"""

import argparse
import io
import time
from pathlib import Path
import subprocess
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


def get_git_file(branch_or_commit: str, file_path: str) -> str:
    cmd = ["git", "show", f"{branch_or_commit}:{file_path}"]
    return subprocess.check_output(cmd, text=True)


def load_all_methods_data(base_dir: Path) -> pd.DataFrame:
    dist_path = base_dir / "results" / "pair_distances.csv"
    if not dist_path.exists():
        raise FileNotFoundError(f"Pair distances not found at: {dist_path}")
    dist_df = pd.read_csv(dist_path)

    # 1. Fine-Tuning and MAML
    ft_maml_path = base_dir / "results" / "distances_with_adaptation_metrics.csv"
    if ft_maml_path.exists():
        ft_maml = pd.read_csv(ft_maml_path)
        if "source_1_x" in ft_maml.columns:
            ft_maml = ft_maml.rename(columns={"source_1_x": "source_1", "source_2_x": "source_2"})
        if "peak_acc" in ft_maml.columns:
            ft_maml = ft_maml.rename(columns={"peak_acc": "peak_accuracy"})
        ft_df = ft_maml[ft_maml["method"] == "fine-tuning"].copy()
        maml_df = ft_maml[ft_maml["method"] == "maml"].copy()
    else:
        raise FileNotFoundError(f"{ft_maml_path} not found.")

    # 2. Knowledge Distillation (KD)
    local_kd_csv = base_dir / "kd_results" / "converge_kd.csv"
    if local_kd_csv.exists():
        kd_raw = pd.read_csv(local_kd_csv)
    else:
        raw_text = get_git_file("origin/kd-erm", "kd_results/converge_kd.csv")
        kd_raw = pd.read_csv(io.StringIO(raw_text))

    kd_raw["pair_label"] = kd_raw.apply(
        lambda r: "+".join(sorted([str(r["source_a"]).strip(), str(r["source_b"]).strip()])),
        axis=1,
    )
    kd_raw["stop_step"] = kd_raw["stopped_at"].astype(int)
    kd_raw["step_to_95"] = kd_raw["converged_at"].astype(int)
    kd_raw["peak_accuracy"] = kd_raw["plateau_acc"].astype(float)
    kd_raw["method"] = "kd-erm"
    kd_df = pd.merge(dist_df, kd_raw[["pair_label", "target", "stop_step", "step_to_95", "peak_accuracy", "method"]], on=["pair_label", "target"])

    # 3. Weight Averaging (WA)
    local_wa_csv = base_dir / "results" / "dinov3" / "aligned_pair_convergence.csv"
    if local_wa_csv.exists():
        wa_raw = pd.read_csv(local_wa_csv)
    else:
        raw_text = get_git_file("origin/weight_averaging", "results/dinov3/aligned_pair_convergence.csv")
        wa_raw = pd.read_csv(io.StringIO(raw_text))

    wa_raw["pair_label"] = wa_raw["sources"].apply(
        lambda s: "+".join(sorted(str(s).strip().split("+")))
    )
    wa_raw["stop_step"] = wa_raw["total_steps"].astype(int)
    wa_raw["step_to_95"] = wa_raw["steps_to_95pct_best"].astype(int)
    wa_raw["peak_accuracy"] = wa_raw["best_accuracy"].astype(float)
    wa_raw["method"] = "weight_averaging"
    wa_df = pd.merge(dist_df, wa_raw[["pair_label", "target", "stop_step", "step_to_95", "peak_accuracy", "method"]], on=["pair_label", "target"])

    # Combine all 4
    cols_to_keep = [
        "source_1", "source_2", "pair_label", "target",
        "joint_otdd", "s1_otdd", "s2_otdd", "mean_otdd", "min_otdd", "max_otdd", "harmonic_otdd",
        "method", "stop_step", "step_to_95", "peak_accuracy"
    ]
    all_df = pd.concat([ft_df[cols_to_keep], maml_df[cols_to_keep], kd_df[cols_to_keep], wa_df[cols_to_keep]], ignore_index=True)
    return all_df


def plot_single(df: pd.DataFrame, method: str, title: str, color: str, marker: str, out_path: Path, dpi: int = 250):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sub = df[df["method"] == method].copy()
    x = sub["joint_otdd"].values
    y = sub["stop_step"].values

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
    ax.set_title(f"{title}: Time to Converge vs. Domain Distance", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.5, loc="upper left")

    plt.tight_layout()
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved {title} plot to: {out_path}")


def plot_quad(df: pd.DataFrame, out_path: Path, dpi: int = 250):
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))

    methods_cfg = [
        ("fine-tuning", "Fine-Tuning", "#0072B2", "o", axes[0, 0]),
        ("maml", "MAML", "#CC79A7", "s", axes[0, 1]),
        ("kd-erm", "Knowledge Distillation (KD)", "#E69F00", "D", axes[1, 0]),
        ("weight_averaging", "Weight Averaging", "#009E73", "^", axes[1, 1]),
    ]

    all_x = df["joint_otdd"].values
    all_y = df["stop_step"].values
    x_pad = (all_x.max() - all_x.min()) * 0.06
    y_pad = (all_y.max() - all_y.min()) * 0.08
    xlim = (all_x.min() - x_pad, all_x.max() + x_pad)
    ylim = (all_y.min() - y_pad, all_y.max() + y_pad)

    for method, title, color, marker, ax in methods_cfg:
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

        # Consistent tight bounds across all 4 panels
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Domain Distance (OTDD)", fontsize=11.5, fontweight="bold", labelpad=6)
        ax.set_ylabel("Steps to Converge (Early Stopping)", fontsize=11.5, fontweight="bold", labelpad=6)
        ax.set_title(f"{title}", fontsize=13.5, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.45, zorder=1)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10, loc="upper left")

    plt.suptitle("Time to Converge vs. Domain Distance Across Adaptation Methods", fontsize=16, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    safe_savefig(fig, out_path, dpi)
    plt.close(fig)
    print(f"Saved 4-method comparison grid to: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("results/early_stop"))
    p.add_argument("--out-csv", type=Path, default=Path("results/all_methods_distances_and_convergence.csv"))
    p.add_argument("--dpi", type=int, default=250)
    args = p.parse_args()

    df = load_all_methods_data(args.base_dir)
    print(f"Combined data shape: {df.shape}")
    print(df["method"].value_counts())

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved combined CSV to: {args.out_csv}")

    # Standalone plots (Okabe-Ito colorblind-accessible palette)
    plot_single(df, "fine-tuning", "Fine-Tuning", "#0072B2", "o", args.out_dir / "ft_convergence_vs_distance.png", args.dpi)
    plot_single(df, "maml", "MAML", "#CC79A7", "s", args.out_dir / "maml_convergence_vs_distance.png", args.dpi)
    plot_single(df, "kd-erm", "Knowledge Distillation (KD)", "#E69F00", "D", args.out_dir / "kd_convergence_vs_distance.png", args.dpi)
    plot_single(df, "weight_averaging", "Weight Averaging", "#009E73", "^", args.out_dir / "weight_averaging_convergence_vs_distance.png", args.dpi)

    # 4-method comparison grid
    plot_quad(df, args.out_dir / "all_methods_convergence_vs_distance.png", args.dpi)


if __name__ == "__main__":
    main()
