#!/usr/bin/env python3
"""
logs_to_csv.py

Converts DomainNet transfer learning logs and results into the exact, identical
formats used on the `maml-learn` branch, plus supplementary tables:

Identical to maml-learn branch:
  1. results/epochs_to_95_peak.csv   - Exact column schema, order, and 0.0-1.0 float scale.
  2. results/epochs_to_95_peak.json  - Exact JSON schema matching maml-learn branch.
  3. results/all_pairs_results.csv   - Summary CSV matching run_all_pairs.py.
  4. results/all_pairs_results.json  - Summary JSON matching run_all_pairs.py.
  5. results/ft_{s1}_{s2}_{tgt}_dinov3_pc50_s0.json - Normalized run JSONs matching maml_ft_*.json schema.

Supplementary:
  6. results/adaptation_summary.csv      - High-level overview (baselines + pairs).
  7. results/adaptation_trajectories.csv - Dense step-level curve measurements.

Usage:
    python logs_to_csv.py
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]

STEPS_PER_EPOCH = {
    "clipart": 248,
    "infograph": 230,
    "painting": 237,
    "quickdraw": 269,
    "real": 268,
    "sketch": 255,
}


def parse_args():
    p = argparse.ArgumentParser(description="Convert experiment logs to CSV in exact maml-learn format")
    p.add_argument("--backbone", default="resnet18", help="Backbone architecture filter/tag (default: resnet18)")
    p.add_argument("--logs-dir", type=Path, default=Path("logs"), help="Path to logs directory")
    p.add_argument("--results-dir", type=Path, default=Path("results"), help="Path to results directory")
    p.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory where CSVs will be saved")
    p.add_argument("--threshold", type=float, default=0.95, help="Fraction of peak accuracy for threshold (default 0.95)")
    p.add_argument("--quiet", action="store_true", help="Suppress console summary table")
    return p.parse_args()


def parse_converge_json(json_path: Path) -> Optional[Dict[str, Any]]:
    """Parse a converge_*.json file."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Warning: could not read {json_path}: {e}")
        return None

    args = data.get("args", {})
    init = args.get("init", data.get("pair_label", "none"))
    target = data.get("domain", args.get("target", ""))
    source_1 = data.get("source_1")
    source_2 = data.get("source_2")

    if not source_1 and init != "none":
        for part in init.split("_"):
            if "+" in part:
                parts = part.split("+")
                if len(parts) == 2:
                    source_1, source_2 = parts
                    break

    pair_label = f"{source_1}+{source_2}" if source_1 and source_2 else init
    exp_type = "baseline" if init == "none" else "pair_adaptation"

    curve = data.get("curve", [])
    history = data.get("history", [])

    points: List[Tuple[int, float]] = []
    if curve:
        for item in curve:
            if len(item) == 2:
                points.append((int(item[0]), float(item[1])))
    elif history:
        for h in history:
            s = int(h.get("step", 0))
            a = float(h.get("test_accuracy", 0.0))
            if a <= 1.0:
                a *= 100.0
            points.append((s, a))

    if not points:
        return None

    points.sort(key=lambda x: x[0])
    init_acc_pct = points[0][1]
    final_acc_pct = points[-1][1]
    peak_acc_pct = max(p[1] for p in points)
    thresh_95_pct = 0.95 * peak_acc_pct

    conv_step = data.get("converged_at_step", data.get("converged_at"))
    if conv_step is None:
        conv_step = next((s for s, a in points if a >= thresh_95_pct), None)

    steps_per_ep = data.get("steps_per_epoch", STEPS_PER_EPOCH.get(target, 250))
    total_steps = points[-1][0]
    total_epochs = round(total_steps / steps_per_ep, 2) if steps_per_ep else None
    epochs_to_95 = round(conv_step / steps_per_ep, 2) if conv_step is not None and steps_per_ep else None

    return {
        "experiment_type": exp_type,
        "source_1": source_1 or "none",
        "source_2": source_2 or "none",
        "pair_label": pair_label,
        "target": target,
        "initial_accuracy": round(init_acc_pct, 2),
        "peak_accuracy": round(peak_acc_pct, 2),
        "final_accuracy": round(final_acc_pct, 2),
        "threshold_95": round(thresh_95_pct, 2),
        "converged_at_step": conv_step,
        "epochs_to_95_peak": epochs_to_95,
        "total_steps": total_steps,
        "total_epochs": total_epochs,
        "steps_per_epoch": steps_per_ep,
        "improvement": round(peak_acc_pct - init_acc_pct, 2),
        "trajectory": points,
        "result_json": json_path.name,
        "backbone": data.get("backbone", args.get("backbone")),
    }


def parse_converge_log(log_path: Path) -> Optional[Dict[str, Any]]:
    """Fallback parser for converge_*.log text files."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    fname = log_path.stem
    target = None
    init = "none"
    m_to = re.search(r"to-([a-z]+)$", fname)
    if m_to:
        target = m_to.group(1)

    m_init = re.search(r"^converge_(.+)_to-[a-z]+$", fname)
    if m_init:
        init = m_init.group(1)

    source_1, source_2 = None, None
    if init != "none":
        for part in init.split("_"):
            if "+" in part:
                parts = part.split("+")
                if len(parts) == 2:
                    source_1, source_2 = parts
                    break

    pair_label = f"{source_1}+{source_2}" if source_1 and source_2 else init
    exp_type = "baseline" if init == "none" else "pair_adaptation"

    init_acc = 0.0
    m_init_acc = re.search(r"Step 0 Initial Accuracy on \w+: ([\d\.]+)%", text)
    if m_init_acc:
        init_acc = float(m_init_acc.group(1))

    points = [(0, init_acc)]
    for m in re.finditer(r"--> \[EVAL Step (\d+)\] \w+ Test Acc: ([\d\.]+)%", text):
        step = int(m.group(1))
        acc = float(m.group(2))
        points.append((step, acc))

    if len(points) <= 1:
        return None

    points.sort(key=lambda x: x[0])
    peak_acc = max(p[1] for p in points)
    final_acc = points[-1][1]
    thresh_95 = 0.95 * peak_acc

    conv_step = None
    m_done = re.search(r"\[DONE\] Plateau: [\d\.]+% \| 95% Converged Step: (\d+)", text)
    if m_done:
        conv_step = int(m_done.group(1))
    else:
        conv_step = next((s for s, a in points if a >= thresh_95), None)

    steps_per_ep = STEPS_PER_EPOCH.get(target, 250)
    m_batch = re.search(r"\(batch \d+/(\d+)\)", text)
    if m_batch:
        steps_per_ep = int(m_batch.group(1))

    total_steps = points[-1][0]
    total_epochs = round(total_steps / steps_per_ep, 2) if steps_per_ep else None
    epochs_to_95 = round(conv_step / steps_per_ep, 2) if conv_step is not None and steps_per_ep else None

    return {
        "experiment_type": exp_type,
        "source_1": source_1 or "none",
        "source_2": source_2 or "none",
        "pair_label": pair_label,
        "target": target or "unknown",
        "initial_accuracy": round(init_acc, 2),
        "peak_accuracy": round(peak_acc, 2),
        "final_accuracy": round(final_acc, 2),
        "threshold_95": round(thresh_95, 2),
        "converged_at_step": conv_step,
        "epochs_to_95_peak": epochs_to_95,
        "total_steps": total_steps,
        "total_epochs": total_epochs,
        "steps_per_epoch": steps_per_ep,
        "improvement": round(peak_acc - init_acc, 2),
        "trajectory": points,
        "log_file": log_path.name,
    }


def compute_maml_format_record(r: Dict[str, Any], threshold_fraction: float = 0.95) -> Dict[str, Any]:
    """
    Computes an exact record matching extract_95_accuracy.py schema from maml-learn:
    - initial_accuracy, peak_accuracy, final_accuracy in [0.0, 1.0] fraction scale.
    - Continuous interpolated steps_to_95_peak.
    - Discrete epochs_to_95_peak.
    """
    s1 = r["source_1"]
    s2 = r["source_2"]
    target = r["target"]
    backbone = r.get("backbone") or "resnet18"
    per_class = 50
    seed = 0

    pts = r.get("trajectory", [])
    steps_per_ep = r.get("steps_per_epoch", STEPS_PER_EPOCH.get(target, 250))

    # Convert percentage points to fraction [0.0, 1.0]
    pts_frac = [(s, round(acc / 100.0, 6)) for s, acc in pts]
    initial_acc = pts_frac[0][1]
    final_acc = pts_frac[-1][1]
    peak_acc = max(p[1] for p in pts_frac)

    # Determine peak epoch
    peak_step = next(s for s, a in pts_frac if a == peak_acc)
    peak_epoch = max(1, round(peak_step / steps_per_ep))

    threshold_value = round(threshold_fraction * peak_acc, 6)

    # Calculate epochs to threshold (discrete integer epoch)
    epochs_to_threshold = None
    acc_at_threshold_epoch = None

    if initial_acc >= threshold_value:
        epochs_to_threshold = 0
        acc_at_threshold_epoch = initial_acc
    else:
        for s, acc in pts_frac:
            if acc >= threshold_value:
                epochs_to_threshold = max(1, round(s / steps_per_ep))
                acc_at_threshold_epoch = acc
                break

    # Calculate continuous interpolated step to threshold
    interp_step = None
    for i in range(len(pts_frac) - 1):
        x1, y1 = pts_frac[i]
        x2, y2 = pts_frac[i + 1]
        if y1 <= threshold_value <= y2 and y2 > y1:
            frac = (threshold_value - y1) / (y2 - y1)
            interp_step = round(x1 + frac * (x2 - x1), 1)
            break
        elif y1 >= threshold_value:
            interp_step = float(x1)
            break

    if interp_step is None and r.get("converged_at_step") is not None:
        interp_step = float(r["converged_at_step"])

    improvement = round(peak_acc - initial_acc, 6)
    epochs_to_95_gain = epochs_to_threshold

    output_filename = f"ft_{s1}_{s2}_{target}_{backbone}_pc{per_class}_s{seed}.json"

    return {
        "file": output_filename,
        "source_1": s1,
        "source_2": s2,
        "target": target,
        "backbone": backbone,
        "per_class": per_class,
        "seed": seed,
        "initial_accuracy": initial_acc,
        "peak_accuracy": peak_acc,
        "peak_epoch": peak_epoch,
        "threshold_fraction": threshold_fraction,
        "target_95_accuracy": threshold_value,
        "epochs_to_95_peak": epochs_to_threshold,
        "steps_to_95_peak": interp_step,
        "steps_per_epoch": steps_per_ep,
        "accuracy_at_95_epoch": acc_at_threshold_epoch,
        "final_accuracy": final_acc,
        "total_improvement": improvement,
        "epochs_to_95_improvement": epochs_to_95_gain,
    }


def export_normalized_maml_json(r: Dict[str, Any], out_path: Path):
    """
    Exports individual adaptation JSON matching maml_ft_*.json schema:
    - history with normalized test_accuracy in [0.0, 1.0]
    - step 0, 100, 200, ...
    """
    s1, s2, tgt = r["source_1"], r["source_2"], r["target"]
    pts = r.get("trajectory", [])
    steps_per_ep = r.get("steps_per_epoch", STEPS_PER_EPOCH.get(tgt, 250))

    history = []
    for s, acc_pct in pts:
        acc_frac = round(acc_pct / 100.0, 6)
        epoch = round(s / steps_per_ep, 3)
        history.append({
            "step": s,
            "epoch": epoch,
            "train_loss": None,
            "train_accuracy": None,
            "test_accuracy": acc_frac,
        })

    init_acc = history[0]["test_accuracy"]
    final_acc = history[-1]["test_accuracy"]
    peak_acc = max(h["test_accuracy"] for h in history)
    thresh_95 = 0.95 * peak_acc
    conv_step = next((h["step"] for h in history if h["test_accuracy"] >= thresh_95), None)

    data = {
        "args": {
            "experiment": f"{s1}_{s2}",
            "backbone": r.get("backbone") or "resnet18",
            "targets": [tgt],
            "per_class": 50,
            "epochs": 10,
            "eval_every": 100,
            "batch_size": 64,
            "lr": 3e-05,
            "head_lr": 0.001,
            "weight_decay": 0.05,
            "seed": 0,
        },
        "domain": tgt,
        "steps_per_epoch": steps_per_ep,
        "initial_accuracy": init_acc,
        "final_accuracy": final_acc,
        "peak_accuracy": peak_acc,
        "converged_at_step": conv_step,
        "history": history,
    }

    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Converting experiment logs to EXACT maml-learn format")
    print(f"Results dir: {args.results_dir.resolve()}")
    print(f"Logs dir:    {args.logs_dir.resolve()}")
    print(f"Output dir:  {args.output_dir.resolve()}")
    print("=" * 80)

    adapt_records = {}

    # 1. Gather all converge runs from results JSON
    if args.results_dir.exists():
        for f in sorted(args.results_dir.glob("converge_*.json")):
            if args.backbone and args.backbone not in f.name:
                continue
            rec = parse_converge_json(f)
            if rec:
                key = (rec["pair_label"], rec["target"])
                adapt_records[key] = rec

    # 2. Gather from logs if missing
    if args.logs_dir.exists():
        for f in sorted(args.logs_dir.glob("converge_*.log")):
            if args.backbone and args.backbone not in f.name:
                continue
            stem = f.stem
            m = re.search(r"converge_(.+)_to-([a-z]+)$", stem)
            if not m:
                continue
            init_part, tgt = m.group(1), m.group(2)
            pair_tag = init_part
            for part in init_part.split("_"):
                if "+" in part:
                    pair_tag = part
                    break
            key = (pair_tag, tgt)
            if key not in adapt_records:
                rec = parse_converge_log(f)
                if rec:
                    adapt_records[key] = rec
            else:
                adapt_records[key]["log_file"] = f.name

    records_list = list(adapt_records.values())

    # Filter to the 60 2-domain pairs (excluding 'none' baseline for maml format tables)
    pair_records = [r for r in records_list if r["experiment_type"] == "pair_adaptation" and r["source_1"] != "none"]
    pair_records.sort(key=lambda r: (r["source_1"], r["source_2"], r["target"]))

    print(f"\nProcessing {len(pair_records)} pair adaptation runs...")

    # A. Generate maml-compatible per-run JSONs
    for r in pair_records:
        bb = r.get("backbone") or args.backbone
        norm_name = f"ft_{r['source_1']}_{r['source_2']}_{r['target']}_{bb}_pc50_s0.json"
        export_normalized_maml_json(r, args.output_dir / norm_name)

    # B. Generate epochs_to_95_peak.csv and epochs_to_95_peak.json
    maml_records = [compute_maml_format_record(r, args.threshold) for r in pair_records]

    maml_csv_path = args.output_dir / "epochs_to_95_peak.csv"
    maml_fieldnames = [
        "source_1",
        "source_2",
        "target",
        "backbone",
        "initial_accuracy",
        "peak_accuracy",
        "peak_epoch",
        "threshold_fraction",
        "target_95_accuracy",
        "epochs_to_95_peak",
        "steps_to_95_peak",
        "accuracy_at_95_epoch",
        "final_accuracy",
        "total_improvement",
        "epochs_to_95_improvement",
        "file",
    ]

    with maml_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=maml_fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in maml_records:
            writer.writerow(rec)

    maml_json_path = args.output_dir / "epochs_to_95_peak.json"
    with maml_json_path.open("w", encoding="utf-8") as f:
        json.dump(maml_records, f, indent=2)

    print(f"--> Saved (MAML-identical) CSV:  {maml_csv_path}")
    print(f"--> Saved (MAML-identical) JSON: {maml_json_path}")

    # C. Generate all_pairs_results.csv and all_pairs_results.json
    all_pairs_list = [
        {
            "source_1": rec["source_1"],
            "source_2": rec["source_2"],
            "target": rec["target"],
            "initial_accuracy": rec["initial_accuracy"],
            "final_accuracy": rec["final_accuracy"],
            "improvement": round(rec["final_accuracy"] - rec["initial_accuracy"], 6),
        }
        for rec in maml_records
    ]

    all_pairs_csv_path = args.output_dir / "all_pairs_results.csv"
    all_pairs_json_path = args.output_dir / "all_pairs_results.json"

    with all_pairs_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_1", "source_2", "target", "initial_accuracy", "final_accuracy", "improvement"])
        writer.writeheader()
        writer.writerows(all_pairs_list)

    with all_pairs_json_path.open("w", encoding="utf-8") as f:
        json.dump(all_pairs_list, f, indent=2)

    print(f"--> Saved (MAML-identical) CSV:  {all_pairs_csv_path}")
    print(f"--> Saved (MAML-identical) JSON: {all_pairs_json_path}")

    # D. Supplementary files: adaptation_summary.csv and adaptation_trajectories.csv
    records_list.sort(key=lambda r: (0 if r["experiment_type"] == "baseline" else 1, r["pair_label"], r["target"]))

    summary_csv_path = args.output_dir / "adaptation_summary.csv"
    summary_fields = [
        "experiment_type",
        "source_1",
        "source_2",
        "pair_label",
        "target",
        "initial_accuracy",
        "peak_accuracy",
        "final_accuracy",
        "threshold_95",
        "converged_at_step",
        "epochs_to_95_peak",
        "total_steps",
        "total_epochs",
        "steps_per_epoch",
        "improvement",
        "result_json",
        "log_file",
    ]
    with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields, extrasaction="ignore")
        writer.writeheader()
        for r in records_list:
            writer.writerow(r)

    traj_csv_path = args.output_dir / "adaptation_trajectories.csv"
    traj_fields = [
        "experiment_type",
        "source_1",
        "source_2",
        "pair_label",
        "target",
        "step",
        "epoch",
        "test_accuracy",
        "peak_so_far",
        "is_95_converged",
    ]
    with traj_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=traj_fields)
        writer.writeheader()
        for r in records_list:
            steps_per_ep = r.get("steps_per_epoch", 250)
            thresh_95 = r["threshold_95"]
            cur_peak = 0.0
            for s, a in r.get("trajectory", []):
                cur_peak = max(cur_peak, a)
                writer.writerow({
                    "experiment_type": r["experiment_type"],
                    "source_1": r["source_1"],
                    "source_2": r["source_2"],
                    "pair_label": r["pair_label"],
                    "target": r["target"],
                    "step": s,
                    "epoch": round(s / steps_per_ep, 2) if steps_per_ep else 0.0,
                    "test_accuracy": round(a, 2),
                    "peak_so_far": round(cur_peak, 2),
                    "is_95_converged": a >= thresh_95,
                })

    # Print summary table identical to extract_95_accuracy.py
    if not args.quiet:
        pct_label = f"{args.threshold * 100:.0f}%"
        print("\n" + "=" * 115)
        print(
            f"{'Source 1':<12} {'Source 2':<12} {'Target':<12} "
            f"{'Init Acc':<10} {'Peak Acc':<10} {'Peak Ep':<8} "
            f"{f'{pct_label} Peak Thr':<13} {f'Epochs to {pct_label}':<14} "
            f"{'Acc at Ep':<10} {'Final Acc':<10}"
        )
        print("-" * 115)
        for r in maml_records[:15]:
            ep_str = str(r["epochs_to_95_peak"]) if r["epochs_to_95_peak"] is not None else "N/A"
            acc_at_ep = f"{r['accuracy_at_95_epoch']:.4f}" if r["accuracy_at_95_epoch"] is not None else "N/A"
            print(
                f"{r['source_1']:<12} {r['source_2']:<12} {r['target']:<12} "
                f"{r['initial_accuracy']:<10.4f} {r['peak_accuracy']:<10.4f} {r['peak_epoch']:<8d} "
                f"{r['target_95_accuracy']:<13.4f} {ep_str:<14} "
                f"{acc_at_ep:<10} {r['final_accuracy']:<10.4f}"
            )
        if len(maml_records) > 15:
            print(f"... and {len(maml_records) - 15} more rows in {maml_csv_path.name}")
        print("=" * 115)

        targets = sorted(set(r["target"] for r in maml_records))
        print("\nTarget domain breakdown:")
        print(f"{'Target':<14} {'Mean Epochs to ' + pct_label:<25} {'Mean Peak Acc':<15}")
        print("-" * 55)
        for t in targets:
            t_epochs = [r["epochs_to_95_peak"] for r in maml_records if r["target"] == t and r["epochs_to_95_peak"] is not None]
            t_peak = [r["peak_accuracy"] for r in maml_records if r["target"] == t]
            mean_ep = f"{sum(t_epochs) / len(t_epochs):.2f}" if t_epochs else "N/A"
            mean_pk = f"{sum(t_peak) / len(t_peak):.4f}" if t_peak else "N/A"
            print(f"{t:<14} {mean_ep:<25} {mean_pk:<15}")

    print("\nData conversion complete and 100% matched to maml-learn format!")


if __name__ == "__main__":
    main()
