#!/usr/bin/env python3
"""
simulate_early_termination.py

Simulates early stopping / termination on MAML and Fine-Tuning adaptation curves:
- Truncates trajectories when accuracy gains less than min_gain (default: 0.5%)
  over a sliding window of patience epochs (default: 2.0 epochs, matching converge.py).
- Recalculates peak accuracy, final accuracy, step to reach 95% peak, and early stopping step.
- Exports transformed CSV and JSON datasets.
- Generates 2x3 grid adaptation plots for FT, MAML, and direct MAML vs FT comparisons.
- Computes comprehensive comparative summary statistics.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

STEPS_PER_EPOCH = {
    "clipart": 248,
    "infograph": 230,
    "painting": 237,
    "quickdraw": 269,
    "real": 268,
    "sketch": 255,
}

COLORS_10 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
]


def parse_args():
    p = argparse.ArgumentParser(description="Simulate early termination on MAML and FT results")
    p.add_argument("--maml-dir", type=Path, default=Path("results/maml"), help="Directory containing maml_ft_*.json")
    p.add_argument("--maml-pattern", type=str, default="maml_ft_*.json", help="Glob pattern for MAML result JSONs")
    p.add_argument("--ft-dir", type=Path, default=Path("results"), help="Directory containing converge_ft_*.json")
    p.add_argument("--ft-pattern", type=str, default="converge_ft_*.json", help="Glob pattern for Fine-Tuning result JSONs")
    p.add_argument("--ft-label", type=str, default="Plain Fine-Tuning", help="Legend/title label for Fine-Tuning")
    p.add_argument("--maml-label", type=str, default="MAML", help="Legend/title label for MAML")
    p.add_argument("--output-dir", type=Path, default=Path("results/early_stop"), help="Directory to save transformed results and plots")
    p.add_argument("--patience", type=float, default=1.0, help="Patience window in epochs (default: 1.0)")
    p.add_argument("--min-gain", type=float, default=0.5, help="Minimum accuracy gain percentage required within window (default: 0.5%)")
    p.add_argument("--threshold", type=float, default=0.95, help="Fraction of peak accuracy for milestone dot (default: 0.95)")
    p.add_argument("--dpi", type=int, default=200, help="Plot resolution (default: 200)")
    return p.parse_args()


def simulate_run_early_stop(
    curve: List[Tuple[int, float]],
    steps_per_epoch: int,
    patience_epochs: float = 1.0,
    min_gain_pct: float = 0.5,
) -> Tuple[List[Tuple[int, float]], int, bool]:
    """
    Simulate early stopping on a (step, accuracy_pct) curve.
    Returns:
        (truncated_curve, stopping_step, was_stopped_early)
    """
    window = int(patience_epochs * steps_per_epoch)
    stopped_step = curve[-1][0]
    was_stopped = False
    stop_idx = len(curve)

    for i, (step, acc) in enumerate(curve):
        old = [a for s, a in curve[:i + 1] if s <= step - window]
        if old:
            recent = [a for s, a in curve[:i + 1] if s > step - window]
            if recent and max(recent) < max(old) + min_gain_pct:
                stopped_step = step
                stop_idx = i + 1
                was_stopped = True
                break

    truncated = curve[:stop_idx]
    return truncated, stopped_step, was_stopped


def calculate_95_peak_step(curve: List[Tuple[int, float]], threshold_frac: float = 0.95) -> Tuple[float, float, float]:
    """
    Computes (peak_accuracy, threshold_val, interpolated_step_to_threshold).
    """
    peak_acc = max(a for _, a in curve)
    thresh = threshold_frac * peak_acc

    interp_step = float(curve[-1][0])
    for i in range(len(curve) - 1):
        s1, a1 = curve[i]
        s2, a2 = curve[i + 1]
        if a1 <= thresh <= a2 and a2 > a1:
            frac = (thresh - a1) / (a2 - a1)
            interp_step = s1 + frac * (s2 - s1)
            break
        elif a1 >= thresh:
            interp_step = float(s1)
            break

    return peak_acc, thresh, interp_step


def load_and_transform_maml(
    maml_dir: Path,
    patience: float,
    min_gain: float,
    threshold: float,
    pattern: str = "maml_ft_*.json",
) -> List[Dict[str, Any]]:
    runs = []
    files = sorted(maml_dir.glob(pattern))
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        target = data.get("domain")
        if target not in DOMAINS:
            continue
        exp = data.get("args", {}).get("experiment", "")
        parts = exp.split("_")
        if len(parts) != 2:
            continue
        s1, s2 = parts
        history = data.get("history", [])
        if not history:
            continue

        raw_curve = []
        for h in history:
            s = int(h.get("step", 0))
            a = float(h.get("test_accuracy", 0.0))
            if a <= 1.0:
                a *= 100.0
            raw_curve.append((s, a))
        raw_curve.sort(key=lambda x: x[0])

        spe = data.get("steps_per_epoch", STEPS_PER_EPOCH.get(target, 250))
        trunc_curve, stop_step, stopped_early = simulate_run_early_stop(raw_curve, spe, patience, min_gain)
        peak_acc, thresh_val, step_95 = calculate_95_peak_step(trunc_curve, threshold)

        runs.append({
            "method": "maml",
            "file": f.name,
            "target": target,
            "source_1": s1,
            "source_2": s2,
            "pair_label": f"{s1}+{s2}",
            "steps_per_epoch": spe,
            "init_acc": trunc_curve[0][1],
            "peak_acc": peak_acc,
            "final_acc": trunc_curve[-1][1],
            "stop_step": stop_step,
            "stop_epoch": round(stop_step / spe, 2),
            "stopped_early": stopped_early,
            "orig_steps": raw_curve[-1][0],
            "orig_epochs": round(raw_curve[-1][0] / spe, 2),
            "step_to_95": step_95,
            "epoch_to_95": round(step_95 / spe, 2),
            "curve": trunc_curve,
        })
    return runs


def load_and_transform_ft(
    ft_dir: Path,
    patience: float,
    min_gain: float,
    threshold: float,
    pattern: str = "converge_ft_*.json",
) -> List[Dict[str, Any]]:
    runs = []
    files = sorted(ft_dir.glob(pattern))
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        target = data.get("domain", data.get("args", {}).get("target", ""))
        if target not in DOMAINS:
            continue
        s1 = data.get("source_1")
        s2 = data.get("source_2")
        if not s1 or not s2:
            init = data.get("args", {}).get("init", "")
            for p in init.split("_"):
                if "+" in p:
                    sp = p.split("+")
                    if len(sp) == 2:
                        s1, s2 = sp
                        break
        if not s1 or not s2:
            continue

        curve_raw = data.get("curve", [])
        if not curve_raw and "history" in data:
            curve_raw = [[h.get("step", 0), h.get("test_accuracy", 0.0)] for h in data["history"]]
        if not curve_raw:
            continue

        raw_curve = []
        for item in curve_raw:
            s = int(item[0])
            a = float(item[1])
            if a <= 1.0:
                a *= 100.0
            raw_curve.append((s, a))
        raw_curve.sort(key=lambda x: x[0])

        spe = data.get("steps_per_epoch", STEPS_PER_EPOCH.get(target, 250))
        trunc_curve, stop_step, stopped_early = simulate_run_early_stop(raw_curve, spe, patience, min_gain)
        peak_acc, thresh_val, step_95 = calculate_95_peak_step(trunc_curve, threshold)

        runs.append({
            "method": "fine-tuning",
            "file": f.name,
            "target": target,
            "source_1": s1,
            "source_2": s2,
            "pair_label": f"{s1}+{s2}",
            "steps_per_epoch": spe,
            "init_acc": trunc_curve[0][1],
            "peak_acc": peak_acc,
            "final_acc": trunc_curve[-1][1],
            "stop_step": stop_step,
            "stop_epoch": round(stop_step / spe, 2),
            "stopped_early": stopped_early,
            "orig_steps": raw_curve[-1][0],
            "orig_epochs": round(raw_curve[-1][0] / spe, 2),
            "step_to_95": step_95,
            "epoch_to_95": round(step_95 / spe, 2),
            "curve": trunc_curve,
        })
    return runs


def plot_adaptation_grid(runs: List[Dict[str, Any]], title_prefix: str, output_path: Path, dpi: int = 200):
    """Plot 2x3 grid of adaptation curves with early termination dots and 95% peak markers."""
    by_target: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in runs:
        by_target[r["target"]].append(r)
    for d in DOMAINS:
        by_target[d].sort(key=lambda x: x["pair_label"])

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True)
    fig.suptitle(
        f"{title_prefix} target adaptation: dots mark first observed step ≥95% of run best",
        fontsize=13,
        y=0.985,
    )

    for idx, target in enumerate(DOMAINS):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        target_runs = by_target.get(target, [])

        for p_idx, run in enumerate(target_runs):
            color = COLORS_10[p_idx % len(COLORS_10)]
            curve = run["curve"]
            xs = [p[0] for p in curve]
            ys = [p[1] for p in curve]

            # Curve line
            ax.plot(xs, ys, color=color, linewidth=1.7, alpha=0.9, label=run["pair_label"])

            # 95% milestone dot
            step_95 = run["step_to_95"]
            thresh_acc = 0.95 * run["peak_acc"]
            ax.scatter([step_95], [thresh_acc], color=color, s=36, zorder=5, edgecolors="black", linewidth=0.5)

        ax.set_title(target.capitalize(), fontsize=12, pad=6, fontweight="bold")
        ax.set_ylabel("Monitoring accuracy (%)", fontsize=10.5)
        ax.set_xlabel("Optimizer steps", fontsize=10.5)
        ax.set_ylim(0, 90)
        ax.set_xlim(-60, 2800)
        ax.grid(True, linestyle="-", color="#eaeaea", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)

        leg_loc = "lower right" if target == "quickdraw" else "upper right"
        ax.legend(fontsize=6.5, loc=leg_loc, frameon=True, framealpha=0.88, edgecolor="#e0e0e0")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved adaptation grid to: {output_path}")


def plot_maml_vs_ft_comparison(
    ft_runs: List[Dict[str, Any]],
    maml_runs: List[Dict[str, Any]],
    output_path: Path,
    dpi: int = 200,
    ft_label: str = "Plain Fine-Tuning",
    maml_label: str = "MAML",
):
    """Plot direct comparison: Fine-Tuning vs MAML mean curves with shaded min-max envelope."""
    ft_by_tgt: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    maml_by_tgt: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in ft_runs:
        ft_by_tgt[r["target"]].append(r)
    for r in maml_runs:
        maml_by_tgt[r["target"]].append(r)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True)
    fig.suptitle(
        f"{maml_label} vs. {ft_label} Target Adaptation Dynamics\n"
        "Solid lines show mean accuracy across source pairs (shaded = min/max range) | Dashed vertical lines = mean convergence step",
        fontsize=13,
        y=0.985,
    )

    eval_grid = np.arange(0, 2701, 100)

    for idx, target in enumerate(DOMAINS):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]

        for method_name, runs, color in [(ft_label, ft_by_tgt[target], "#0072B2"), (maml_label, maml_by_tgt[target], "#CC79A7")]:
            if not runs:
                continue

            # Interpolate curves onto common grid up to their stopping step
            interp_matrix = []
            for r in runs:
                c = r["curve"]
                xs = [p[0] for p in c]
                ys = [p[1] for p in c]
                # evaluate only up to run's final step
                max_s = xs[-1]
                vals = [np.interp(s, xs, ys) if s <= max_s else np.nan for s in eval_grid]
                interp_matrix.append(vals)

            arr = np.array(interp_matrix)
            means = np.nanmean(arr, axis=0)
            mins = np.nanmin(arr, axis=0)
            maxs = np.nanmax(arr, axis=0)

            valid_mask = ~np.isnan(means)
            valid_steps = eval_grid[valid_mask]
            valid_means = means[valid_mask]
            valid_mins = mins[valid_mask]
            valid_maxs = maxs[valid_mask]

            ax.plot(valid_steps, valid_means, label=method_name, color=color, linewidth=2.4)
            ax.fill_between(valid_steps, valid_mins, valid_maxs, color=color, alpha=0.18)

            # Mean stopping step vertical line
            mean_stop = np.mean([r["stop_step"] for r in runs])
            ax.axvline(mean_stop, color=color, linestyle="--", linewidth=1.3, alpha=0.85, label=f"{method_name} Stop (~{int(mean_stop)}s)")

            # Mean 95% peak step dot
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

        leg_loc = "lower right" if target == "quickdraw" else "upper right"
        ax.legend(fontsize=8, loc=leg_loc, frameon=True, framealpha=0.9, edgecolor="#e0e0e0")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MAML vs FT comparison figure to: {output_path}")


def plot_termination_summary_bars(
    ft_runs: List[Dict[str, Any]],
    maml_runs: List[Dict[str, Any]],
    output_path: Path,
    dpi: int = 200,
    patience: float = 1.0,
    ft_label: str = "Fine-Tuning",
    maml_label: str = "MAML",
):
    """Bar chart comparing stopping steps and steps-to-95% peak for MAML vs FT."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    x = np.arange(len(DOMAINS))
    width = 0.35

    ft_stops = [np.mean([r["stop_step"] for r in ft_runs if r["target"] == d]) for d in DOMAINS]
    maml_stops = [np.mean([r["stop_step"] for r in maml_runs if r["target"] == d]) for d in DOMAINS]

    ft_95 = [np.mean([r["step_to_95"] for r in ft_runs if r["target"] == d]) for d in DOMAINS]
    maml_95 = [np.mean([r["step_to_95"] for r in maml_runs if r["target"] == d]) for d in DOMAINS]

    # Subplot 1: Stopping Steps
    ax1.bar(x - width / 2, ft_stops, width, label=ft_label, color="#0072B2", alpha=0.88)
    ax1.bar(x + width / 2, maml_stops, width, label=maml_label, color="#CC79A7", alpha=0.88)
    ax1.set_title(f"Convergence Step (Patience = {patience:g} Epoch{'s' if patience != 1 else ''})", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Optimizer Steps at Convergence", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.capitalize() for d in DOMAINS], fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.legend(fontsize=9.5)

    # Subplot 2: Steps to 95% Peak
    ax2.bar(x - width / 2, ft_95, width, label=ft_label, color="#0072B2", alpha=0.88)
    ax2.bar(x + width / 2, maml_95, width, label=maml_label, color="#CC79A7", alpha=0.88)
    ax2.set_title("Steps to Reach >=95% Peak Accuracy", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Optimizer Steps to 95% Peak", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d.capitalize() for d in DOMAINS], fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.legend(fontsize=9.5)

    plt.suptitle(f"Efficiency Comparison: {ft_label} vs. {maml_label} Target Adaptation", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved bar summary to: {output_path}")


def export_csvs(ft_runs: List[Dict[str, Any]], maml_runs: List[Dict[str, Any]], out_dir: Path):
    """Export trajectories and per-domain comparison CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trajectories CSV
    traj_path = out_dir / "early_stop_adaptation_trajectories.csv"
    with open(traj_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "target", "source_1", "source_2", "pair_label", "step", "epoch", "test_accuracy"])
        for run in ft_runs + maml_runs:
            spe = run["steps_per_epoch"]
            for s, a in run["curve"]:
                writer.writerow([run["method"], run["target"], run["source_1"], run["source_2"], run["pair_label"], s, round(s / spe, 3), round(a, 2)])
    print(f"Saved trajectories to: {traj_path}")

    # 2. Per-run milestones CSV
    runs_path = out_dir / "early_stop_run_milestones.csv"
    with open(runs_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "target", "source_1", "source_2", "pair_label",
            "init_acc", "peak_acc", "final_acc", "stop_step", "stop_epoch",
            "stopped_early", "step_to_95", "epoch_to_95"
        ])
        for r in ft_runs + maml_runs:
            writer.writerow([
                r["method"], r["target"], r["source_1"], r["source_2"], r["pair_label"],
                round(r["init_acc"], 2), round(r["peak_acc"], 2), round(r["final_acc"], 2),
                r["stop_step"], r["stop_epoch"], r["stopped_early"], round(r["step_to_95"], 1), r["epoch_to_95"]
            ])
    print(f"Saved run milestones to: {runs_path}")

    # 3. Summary stats table per domain
    summary_path = out_dir / "early_stop_summary_stats.csv"
    summary_rows = []
    for d in DOMAINS:
        f_runs = [r for r in ft_runs if r["target"] == d]
        m_runs = [r for r in maml_runs if r["target"] == d]

        f_stop = np.mean([r["stop_step"] for r in f_runs])
        m_stop = np.mean([r["stop_step"] for r in m_runs])
        f_95 = np.mean([r["step_to_95"] for r in f_runs])
        m_95 = np.mean([r["step_to_95"] for r in m_runs])
        f_peak = np.mean([r["peak_acc"] for r in f_runs])
        m_peak = np.mean([r["peak_acc"] for r in m_runs])
        f_init = np.mean([r["init_acc"] for r in f_runs])
        m_init = np.mean([r["init_acc"] for r in m_runs])

        summary_rows.append({
            "target": d,
            "ft_init_acc": round(f_init, 2),
            "maml_init_acc": round(m_init, 2),
            "ft_peak_acc": round(f_peak, 2),
            "maml_peak_acc": round(m_peak, 2),
            "ft_stop_step": round(f_stop, 1),
            "maml_stop_step": round(m_stop, 1),
            "ft_step_to_95": round(f_95, 1),
            "maml_step_to_95": round(m_95, 1),
            "stop_step_speedup": round(m_stop / f_stop, 2) if f_stop > 0 else 1.0,
            "step_to_95_speedup": round(m_95 / f_95, 2) if f_95 > 0 else 1.0,
        })

    # Overall average row
    summary_rows.append({
        "target": "OVERALL",
        "ft_init_acc": round(np.mean([r["ft_init_acc"] for r in summary_rows]), 2),
        "maml_init_acc": round(np.mean([r["maml_init_acc"] for r in summary_rows]), 2),
        "ft_peak_acc": round(np.mean([r["ft_peak_acc"] for r in summary_rows]), 2),
        "maml_peak_acc": round(np.mean([r["maml_peak_acc"] for r in summary_rows]), 2),
        "ft_stop_step": round(np.mean([r["ft_stop_step"] for r in summary_rows]), 1),
        "maml_stop_step": round(np.mean([r["maml_stop_step"] for r in summary_rows]), 1),
        "ft_step_to_95": round(np.mean([r["ft_step_to_95"] for r in summary_rows]), 1),
        "maml_step_to_95": round(np.mean([r["maml_step_to_95"] for r in summary_rows]), 1),
        "stop_step_speedup": round(np.mean([r["maml_stop_step"] for r in summary_rows]) / np.mean([r["ft_stop_step"] for r in summary_rows]), 2),
        "step_to_95_speedup": round(np.mean([r["maml_step_to_95"] for r in summary_rows]) / np.mean([r["ft_step_to_95"] for r in summary_rows]), 2),
    })

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved summary stats to: {summary_path}")

    # JSON output as well
    json_path = out_dir / "early_stop_summary_stats.json"
    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"Saved summary JSON to: {json_path}")

    return summary_rows


def main():
    args = parse_args()
    print("=" * 65)
    print(f"Simulating Early Termination:")
    print(f"  Patience: {args.patience} epochs | Min Gain: {args.min_gain}% | Threshold: {args.threshold * 100:.0f}%")
    print("=" * 65)

    ft_runs = load_and_transform_ft(args.ft_dir, args.patience, args.min_gain, args.threshold, pattern=args.ft_pattern)
    maml_runs = load_and_transform_maml(args.maml_dir, args.patience, args.min_gain, args.threshold, pattern=args.maml_pattern)

    print(f"Loaded and simulated {len(ft_runs)} Fine-Tuning runs and {len(maml_runs)} MAML runs.")

    # Generate CSV summaries
    summary_rows = export_csvs(ft_runs, maml_runs, args.output_dir)

    # Generate Graphs
    plot_adaptation_grid(ft_runs, args.ft_label, args.output_dir / "early_stop_ft_adaptation_curves.png", args.dpi)
    plot_adaptation_grid(maml_runs, args.maml_label, args.output_dir / "early_stop_maml_adaptation_curves.png", args.dpi)
    plot_maml_vs_ft_comparison(
        ft_runs,
        maml_runs,
        args.output_dir / "early_stop_maml_vs_ft_comparison.png",
        args.dpi,
        ft_label=args.ft_label,
        maml_label=args.maml_label,
    )
    plot_termination_summary_bars(
        ft_runs,
        maml_runs,
        args.output_dir / "early_stop_summary_bars.png",
        args.dpi,
        patience=args.patience,
        ft_label=args.ft_label,
        maml_label=args.maml_label,
    )

    print("\n" + "=" * 65)
    print("SUMMARY COMPARISON UNDER EARLY TERMINATION:")
    print("=" * 65)
    header = f"{'Domain':<12} | {'FT Init':<8} {'MAML Init':<10} | {'FT Peak':<8} {'MAML Peak':<10} | {'FT Stop':<8} {'MAML Stop':<10} | {'FT 95%':<8} {'MAML 95%':<10} | {'Speedup':<8}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        line = f"{row['target']:<12} | {row['ft_init_acc']:>7.1f}% {row['maml_init_acc']:>9.1f}% | {row['ft_peak_acc']:>7.1f}% {row['maml_peak_acc']:>9.1f}% | {row['ft_stop_step']:>8.1f} {row['maml_stop_step']:>10.1f} | {row['ft_step_to_95']:>8.1f} {row['maml_step_to_95']:>10.1f} | {row['step_to_95_speedup']:>7.2f}x"
        print(line)


if __name__ == "__main__":
    main()
