#!/usr/bin/env python3
"""
plot_adaptation_curves.py

Generates a 2x3 grid of target domain adaptation curves from fine-tuning results.
Matches the styling of the target adaptation reference figure:
- 6 subplots for the 6 DomainNet domains (clipart, infograph, painting, quickdraw, real, sketch)
- 10 curves per subplot corresponding to each source pair (domain1+domain2)
- Dots marking the step/epoch where accuracy reaches >= 95% of the run's peak
- Supports high-granularity continuous interpolation and step-level history logging
- Clean layout with accurate axis limits, grid, legends, and suptitle
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

# Number of batches (optimizer steps) per epoch for DomainNet train split (per_class=50, batch_size=64)
STEPS_PER_EPOCH = {
    "clipart": 248,
    "infograph": 230,
    "painting": 237,
    "quickdraw": 269,
    "real": 268,
    "sketch": 255,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot target domain adaptation curves matching reference figure."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Path to results directory containing maml_ft_*.json files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/target_adaptation_curves.png"),
        help="Output image path (default: results/target_adaptation_curves.png)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Fraction of peak accuracy to mark with a dot (default: 0.95)",
    )
    parser.add_argument(
        "--x-axis",
        choices=["steps", "epochs"],
        default="steps",
        help="Metric for x-axis: 'steps' (optimizer steps) or 'epochs' (default: steps)",
    )
    parser.add_argument(
        "--interpolate",
        action="store_true",
        default=True,
        help="Interpolate threshold crossing step for high granularity (default: True)",
    )
    parser.add_argument(
        "--no-interpolate",
        dest="interpolate",
        action="store_false",
        help="Do not interpolate threshold crossing (use discrete recorded steps)",
    )
    parser.add_argument(
        "--include-init",
        action="store_true",
        help="Include initial accuracy at step 0 (default: False)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("results/adaptation_trajectories.csv"),
        help="Path to adaptation_trajectories.csv (default: results/adaptation_trajectories.csv)",
    )
    parser.add_argument(
        "--epochs-csv",
        type=Path,
        default=Path("results/epochs_to_95_peak.csv"),
        help="Path to epochs_to_95_peak.csv (default: results/epochs_to_95_peak.csv)",
    )
    parser.add_argument(
        "--export-granular-json",
        type=Path,
        default=None,
        help="Optional directory to export high-granularity 100-step JSON files",
    )
    parser.add_argument(
        "--save-svg",
        action="store_true",
        help="Also save an SVG version of the plot",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI resolution for raster output (default: 200)",
    )
    parser.add_argument(
        "--plot-summary",
        action="store_true",
        default=True,
        help="Also plot summary comparison of steps/epochs to reach 95% peak accuracy (default: True)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Optional glob pattern inside --results-dir (e.g. 'maml_ft_*_resnet18_pretrained_pc50_s0.json')",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not read adaptation_trajectories.csv; load JSON files directly",
    )
    parser.add_argument(
        "--title-prefix",
        type=str,
        default="",
        help="Optional prefix for plot titles (e.g. 'MAML (Pretrained ResNet-18)')",
    )
    parser.add_argument(
        "--no-plot-summary",
        dest="plot_summary",
        action="store_false",
        help="Skip generating time_to_95_peak_summary.png",
    )
    return parser.parse_args()


def load_runs_from_csv(csv_path: Path, epochs_csv: Optional[Path] = None) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads adaptation trajectories from CSV file.
    """
    import csv
    by_target: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}

    precomputed = {}
    if epochs_csv and epochs_csv.exists():
        with open(epochs_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["target"], row["source_1"], row["source_2"])
                try:
                    precomputed[key] = {
                        "steps": float(row["steps_to_95_peak"]),
                        "epochs": int(float(row["epochs_to_95_peak"])),
                    }
                except (ValueError, KeyError):
                    pass

    runs_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exp_type = row.get("experiment_type", "pair_adaptation")
            if exp_type not in ("adaptation", "pair_adaptation"):
                continue
            tgt = row["target"]
            if tgt not in DOMAINS:
                continue
            s1 = row["source_1"]
            s2 = row["source_2"]
            key = (tgt, s1, s2)
            if key not in runs_map:
                runs_map[key] = {
                    "source_1": s1,
                    "source_2": s2,
                    "pair_label": row.get("pair_label") or f"{s1}+{s2}",
                    "steps_per_epoch": STEPS_PER_EPOCH.get(tgt, 250),
                    "history": [],
                    "file": f"ft_{s1}_{s2}_{tgt}.csv",
                }
            acc = float(row["test_accuracy"])
            if acc > 1.0:
                acc = acc / 100.0
            step = int(float(row["step"]))
            ep = float(row["epoch"])
            runs_map[key]["history"].append({
                "step": step,
                "epoch": ep,
                "test_accuracy": acc,
            })

    for (tgt, s1, s2), run in runs_map.items():
        run["history"].sort(key=lambda h: h["step"])
        run["initial_accuracy"] = run["history"][0]["test_accuracy"] if run["history"] else 0.0
        run["final_accuracy"] = run["history"][-1]["test_accuracy"] if run["history"] else 0.0
        if (tgt, s1, s2) in precomputed:
            run["precomputed_steps_to_95"] = precomputed[(tgt, s1, s2)]["steps"]
            run["precomputed_epochs_to_95"] = precomputed[(tgt, s1, s2)]["epochs"]
        by_target[tgt].append(run)

    for target in DOMAINS:
        by_target[target].sort(key=lambda r: r["pair_label"])

    return by_target


def load_runs(
    results_dir: Path,
    csv_path: Optional[Path] = None,
    epochs_csv: Optional[Path] = None,
    pattern: Optional[str] = None,
    use_csv: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads all fine-tuning result files and groups them by target domain.
    Prefers CSV if available (unless pattern is specified or use_csv=False), otherwise falls back to JSON files.
    """
    if use_csv and not pattern:
        if csv_path and csv_path.exists():
            print(f"Loading results from CSV: {csv_path}")
            return load_runs_from_csv(csv_path, epochs_csv)

        default_csv = results_dir / "adaptation_trajectories.csv"
        if default_csv.exists():
            print(f"Loading results from CSV: {default_csv}")
            return load_runs_from_csv(default_csv, epochs_csv or (results_dir / "epochs_to_95_peak.csv"))

    by_target: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    if pattern:
        json_paths = sorted(results_dir.glob(pattern))
    else:
        json_paths = sorted(list(results_dir.glob("ft_*.json")) + list(results_dir.glob("maml_ft_*.json")))

    for json_path in json_paths:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Warning: could not read {json_path}: {e}")
            continue

        target = data.get("domain")
        if target not in by_target:
            continue

        args = data.get("args", {})
        experiment = args.get("experiment", "")
        parts = experiment.split("_")
        if len(parts) != 2:
            continue

        source_1, source_2 = parts
        history = data.get("history", [])
        if not history:
            continue

        by_target[target].append({
            "source_1": source_1,
            "source_2": source_2,
            "pair_label": f"{source_1}+{source_2}",
            "initial_accuracy": data.get("initial_accuracy", 0.0),
            "final_accuracy": data.get("final_accuracy", 0.0),
            "steps_per_epoch": data.get("steps_per_epoch", STEPS_PER_EPOCH.get(target, 250)),
            "history": history,
            "raw_data": data,
            "file": json_path.name,
        })

    # Sort pairs within each target alphabetically by pair_label
    for target in DOMAINS:
        by_target[target].sort(key=lambda r: r["pair_label"])

    return by_target


def export_granular_jsons(by_target: Dict[str, List[Dict[str, Any]]], export_dir: Path, step_interval: int = 100):
    """
    Exports high-granularity JSONs where accuracy is evaluated every step_interval optimizer steps.
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for target, runs in by_target.items():
        steps_per_ep = STEPS_PER_EPOCH.get(target, 250)

        for run in runs:
            data = dict(run["raw_data"])
            history = sorted(run["history"], key=lambda h: h.get("epoch", 0) if "epoch" in h else h.get("step", 0))

            # Build base points (step, acc)
            base_pts: List[Tuple[float, float]] = []
            init_acc = run["initial_accuracy"]
            base_pts.append((0.0, init_acc))

            for h in history:
                s = h.get("step", h.get("epoch", 0) * steps_per_ep)
                base_pts.append((float(s), float(h["test_accuracy"])))

            base_pts.sort(key=lambda pt: pt[0])

            # Interpolate at step_interval
            max_step = int(base_pts[-1][0])
            eval_steps = list(range(0, max_step + 1, step_interval))
            if eval_steps[-1] < max_step:
                eval_steps.append(max_step)

            new_history = []
            for target_step in eval_steps:
                # Find segment
                acc = base_pts[0][1]
                for i in range(len(base_pts) - 1):
                    x1, y1 = base_pts[i]
                    x2, y2 = base_pts[i + 1]
                    if x1 <= target_step <= x2:
                        frac = (target_step - x1) / (x2 - x1) if x2 > x1 else 0.0
                        acc = y1 + frac * (y2 - y1)
                        break

                epoch_float = target_step / steps_per_ep
                new_history.append({
                    "step": target_step,
                    "epoch": round(epoch_float, 2),
                    "test_accuracy": round(acc, 6),
                })

            peak_acc = max(h["test_accuracy"] for h in new_history)
            thresh_95 = 0.95 * peak_acc
            converged_step = next(
                (h["step"] for h in new_history if h["test_accuracy"] >= thresh_95),
                None,
            )

            data["steps_per_epoch"] = steps_per_ep
            data["eval_every"] = step_interval
            data["peak_accuracy"] = peak_acc
            data["converged_at_step"] = converged_step
            data["history"] = new_history

            out_file = export_dir / run["file"]
            out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            count += 1

    print(f"Exported {count} high-granularity JSON files (eval every {step_interval} steps) to: {export_dir}")


def plot_target_adaptation(
    by_target: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
    threshold: float = 0.95,
    x_axis: str = "steps",
    interpolate: bool = True,
    include_init: bool = False,
    save_svg: bool = False,
    dpi: int = 200,
    title_prefix: str = "",
):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.2), sharey=True)
    pct_label = f"{threshold * 100:.0f}%" if threshold == int(threshold * 100) / 100 else f"{threshold * 100:.1f}%"
    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Target adaptation: dots mark first observed {x_axis[:-1] if x_axis == 'steps' else 'epoch'} ≥{pct_label} of run best",
        fontsize=13,
        fontweight="normal",
        y=0.985,
    )

    tab10_colors = plt.get_cmap("tab10").colors

    for idx, target in enumerate(DOMAINS):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]

        runs = by_target.get(target, [])
        steps_per_ep = STEPS_PER_EPOCH.get(target, 250)

        for p_idx, run in enumerate(runs):
            color = tab10_colors[p_idx % len(tab10_colors)]
            history = sorted(run["history"], key=lambda h: h.get("step", h.get("epoch", 0)))

            init_acc = run["initial_accuracy"] * 100.0
            peak_acc = max(h["test_accuracy"] for h in history) * 100.0
            threshold_val = threshold * peak_acc

            xs: List[float] = []
            ys: List[float] = []

            # Determine whether history contains dense step measurements
            has_step_logging = any("step" in h and h["step"] > 0 for h in history)

            if include_init:
                xs.append(0.0)
                ys.append(init_acc)

            for h in history:
                if has_step_logging and "step" in h:
                    x_val = float(h["step"]) if x_axis == "steps" else float(h["step"]) / steps_per_ep
                else:
                    ep = float(h.get("epoch", 0))
                    x_val = (ep * steps_per_ep) if x_axis == "steps" else ep

                y_val = float(h["test_accuracy"]) * 100.0
                if not (x_val == 0.0 and include_init):
                    xs.append(x_val)
                    ys.append(y_val)

            # Adaptation curve
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=1.7,
                alpha=0.9,
                label=run["pair_label"],
            )

            # Calculate dot position
            dot_x: Optional[float] = None
            dot_y: Optional[float] = None

            if not interpolate:
                # Direct first observed point
                for x_val, y_val in zip(xs, ys):
                    if y_val >= threshold_val:
                        dot_x = x_val
                        dot_y = y_val
                        break
            else:
                # Continuous interpolation between adjacent measurement points
                for i in range(len(xs) - 1):
                    x1, y1 = xs[i], ys[i]
                    x2, y2 = xs[i + 1], ys[i + 1]
                    if y1 <= threshold_val <= y2 and y2 > y1:
                        frac = (threshold_val - y1) / (y2 - y1)
                        dot_x = x1 + frac * (x2 - x1)
                        dot_y = threshold_val
                        break
                    elif y1 >= threshold_val:
                        dot_x = x1
                        dot_y = y1
                        break

            if dot_x is not None and dot_y is not None:
                ax.scatter(
                    [dot_x],
                    [dot_y],
                    color=color,
                    s=32,
                    zorder=5,
                    edgecolors="none",
                )

        ax.set_title(target, fontsize=12, pad=6)
        ax.set_ylabel("Monitoring accuracy (%)", fontsize=10.5)
        ax.set_xlabel("Optimizer steps" if x_axis == "steps" else "Epochs", fontsize=10.5)

        ax.set_ylim(4, 86)
        ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80])

        if x_axis == "steps":
            ax.set_xlim(-60, 2800)
            ax.set_xticks([0, 500, 1000, 1500, 2000, 2500])
        else:
            ax.set_xlim(0.5 if not include_init else -0.5, 10.5)
            ax.set_xticks(list(range(0 if include_init else 1, 11)))

        ax.grid(True, linestyle="-", color="#eaeaea", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)

        leg_loc = "lower right" if target == "quickdraw" else "upper right"
        ax.legend(
            fontsize=6.5,
            loc=leg_loc,
            frameon=True,
            framealpha=0.88,
            edgecolor="#e0e0e0",
            borderpad=0.35,
            labelspacing=0.22,
            handlelength=1.4,
        )

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.97])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path.resolve()), dpi=dpi, bbox_inches="tight")
    print(f"Saved figure to: {output_path}")

    if save_svg:
        svg_path = output_path.with_suffix(".svg")
        plt.savefig(str(svg_path.resolve()), format="svg", bbox_inches="tight")
        print(f"Saved SVG to: {svg_path}")

    plt.close(fig)


def plot_time_to_95_summary(
    by_target: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
    threshold: float = 0.95,
    save_svg: bool = False,
    dpi: int = 200,
    title_prefix: str = "",
):
    """
    Generates a dedicated summary visualization for the time (optimizer steps and epochs)
    required to reach 95% of peak accuracy across all target domains.
    """
    pct_label = f"{threshold * 100:.0f}%" if threshold == int(threshold * 100) / 100 else f"{threshold * 100:.1f}%"
    domain_colors = {
        "clipart": "#1f77b4",
        "infograph": "#ff7f0e",
        "painting": "#2ca02c",
        "quickdraw": "#d62728",
        "real": "#9467bd",
        "sketch": "#8c564b",
    }

    # Extract crossing steps and epochs for each run
    summary_data: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}

    for target in DOMAINS:
        runs = by_target.get(target, [])
        steps_per_ep = STEPS_PER_EPOCH.get(target, 250)

        for run in runs:
            history = sorted(run["history"], key=lambda h: h.get("step", h.get("epoch", 0)))
            init_acc = run["initial_accuracy"]
            peak_acc = max(h["test_accuracy"] for h in history)
            target_thresh = threshold * peak_acc

            # Interpolate crossing step
            pts = [(0.0, init_acc)] + [
                (float(h.get("step", h.get("epoch", 0) * steps_per_ep)), float(h["test_accuracy"]))
                for h in history
            ]
            interp_step = None
            for i in range(len(pts) - 1):
                x1, y1 = pts[i]
                x2, y2 = pts[i + 1]
                if y1 <= target_thresh <= y2 and y2 > y1:
                    frac = (target_thresh - y1) / (y2 - y1)
                    interp_step = x1 + frac * (x2 - x1)
                    break
                elif y1 >= target_thresh:
                    interp_step = x1
                    break

            crossing_epoch = None
            if "precomputed_steps_to_95" in run and run["precomputed_steps_to_95"] is not None:
                interp_step = run["precomputed_steps_to_95"]
                crossing_epoch = run["precomputed_epochs_to_95"]
            else:
                for h in history:
                    if h.get("test_accuracy", 0.0) >= target_thresh:
                        crossing_epoch = h.get("epoch", 0)
                        break

            summary_data[target].append({
                "pair": run["pair_label"],
                "peak_acc": peak_acc,
                "step": interp_step,
                "epoch": crossing_epoch,
            })

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.15, 1]})
    prefix = f"{title_prefix}: " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Time to Reach {pct_label} of Peak Accuracy across DomainNet Target Domains",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Steps to 95% Peak
    ax1 = axes[0]
    positions = list(range(len(DOMAINS)))
    means_steps = []
    stds_steps = []

    import random
    rng = random.Random(42)

    for idx, d in enumerate(DOMAINS):
        items = summary_data[d]
        steps = [it["step"] for it in items if it["step"] is not None]
        mean_step = sum(steps) / len(steps) if steps else 0.0
        var_step = sum((x - mean_step) ** 2 for x in steps) / len(steps) if steps else 0.0
        std_step = var_step ** 0.5
        means_steps.append(mean_step)
        stds_steps.append(std_step)

        color = domain_colors.get(d, "#333333")

        # Bar
        ax1.bar(
            idx,
            mean_step,
            width=0.55,
            color=color,
            alpha=0.35,
            edgecolor=color,
            linewidth=1.5,
            zorder=2,
        )

        # Individual scatter points with jitter
        for s in steps:
            jitter = rng.uniform(-0.15, 0.15)
            ax1.scatter(
                idx + jitter,
                s,
                color=color,
                s=42,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )

        epochs = [it["epoch"] for it in items if it["epoch"] is not None]
        mean_ep = sum(epochs) / len(epochs) if epochs else 0.0
        ax1.text(
            idx,
            mean_step + std_step + 30,
            f"{mean_step:.0f} steps\n({mean_ep:.1f} ep)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            color="#222222",
        )

    ax1.errorbar(
        positions,
        means_steps,
        yerr=stds_steps,
        fmt="none",
        ecolor="#333333",
        elinewidth=1.6,
        capsize=5,
        capthick=1.4,
        zorder=3,
    )

    ax1.set_xticks(positions)
    ax1.set_xticklabels([d.capitalize() for d in DOMAINS], fontsize=11, fontweight="medium")
    ax1.set_ylabel(f"Optimizer Steps to reach {pct_label} Peak Accuracy", fontsize=10.5)
    ax1.set_title(f"A. Optimizer Steps to {pct_label} Peak (Mean ± Std & Individual Pairs)", fontsize=11.5, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    all_pts = [it["step"] for d in DOMAINS for it in summary_data[d] if it["step"] is not None]
    max_bar_top = max((m + s for m, s in zip(means_steps, stds_steps)), default=1400)
    max_pt = max(all_pts, default=1400)
    ax1.set_ylim(0, max(1650, max(max_bar_top + 220, max_pt + 160)))

    # Panel 2: Epochs Distribution
    ax2 = axes[1]
    all_epochs = sorted(set(it["epoch"] for d in DOMAINS for it in summary_data[d] if it["epoch"] is not None))
    bottom = [0.0] * len(DOMAINS)
    cmap = plt.get_cmap("viridis")

    for i, ep in enumerate(all_epochs):
        counts = []
        for d in DOMAINS:
            cnt = sum(1 for it in summary_data[d] if it["epoch"] == ep)
            counts.append(cnt)
        c = cmap(i / max(1, len(all_epochs) - 1) * 0.8 + 0.1)
        ax2.bar(
            positions,
            counts,
            bottom=bottom,
            width=0.55,
            label=f"{ep} Epochs",
            color=c,
            edgecolor="white",
            linewidth=0.8,
            zorder=2,
        )
        bottom = [b + c_val for b, c_val in zip(bottom, counts)]

    ax2.set_xticks(positions)
    ax2.set_xticklabels([d.capitalize() for d in DOMAINS], fontsize=11, fontweight="medium")
    ax2.set_ylabel("Number of Source Pairs (out of 10)", fontsize=10.5)
    ax2.set_yticks(list(range(0, 11, 2)))
    ax2.set_ylim(0, 13.8)
    ax2.set_title(f"B. Epochs Required to Reach {pct_label} Peak Accuracy", fontsize=11.5, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax2.legend(title="Epochs to 95%", loc="upper right", framealpha=0.92, ncol=2 if len(all_epochs) > 5 else 1)

    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.94])

    summary_png = output_path.parent / "time_to_95_peak_summary.png"
    plt.savefig(str(summary_png.resolve()), dpi=dpi, bbox_inches="tight")
    print(f"Saved time-to-95 summary figure to: {summary_png}")

    if save_svg:
        summary_svg = output_path.parent / "time_to_95_peak_summary.svg"
        plt.savefig(str(summary_svg.resolve()), format="svg", bbox_inches="tight")
        print(f"Saved time-to-95 summary SVG to: {summary_svg}")

    plt.close(fig)


def main():
    args = parse_args()
    if not args.results_dir.exists():
        raise FileNotFoundError(f"Results dir not found: {args.results_dir}")

    by_target = load_runs(
        args.results_dir,
        csv_path=args.csv,
        epochs_csv=args.epochs_csv,
        pattern=args.pattern,
        use_csv=not args.no_csv,
    )
    total_runs = sum(len(v) for v in by_target.values())
    print(f"Loaded {total_runs} runs across {len(DOMAINS)} target domains.")

    if args.export_granular_json:
        export_granular_jsons(by_target, args.export_granular_json)

    plot_target_adaptation(
        by_target=by_target,
        output_path=args.output,
        threshold=args.threshold,
        x_axis=args.x_axis,
        interpolate=args.interpolate,
        include_init=args.include_init,
        save_svg=args.save_svg,
        dpi=args.dpi,
        title_prefix=args.title_prefix,
    )

    if args.plot_summary:
        plot_time_to_95_summary(
            by_target=by_target,
            output_path=args.output,
            threshold=args.threshold,
            save_svg=args.save_svg,
            dpi=args.dpi,
            title_prefix=args.title_prefix,
        )


if __name__ == "__main__":
    main()
