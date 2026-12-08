"""ResNet-18 ablation: report (kd_results/r18/), and the ResNet-18 features for the OTDD.

  python kd_r18_report.py features --manifest shared_manifest.json
      -> results/features_resnet18_in1k_man50.pt; then, with pair_distances.py (fine-tuning-results branch):
         python pair_distances.py --cache-features results/features_resnet18_in1k_man50.pt \\
             --output-csv results/pair_distances_r18.csv --output-json results/pair_distances_r18.json
  python kd_r18_report.py report --dinov3-distances results/pair_distances.csv
      -> kd_results/r18/ (RESULTS_R18.md, figure, CSVs, converge_runs/)

Inputs of `report`: results/converge_r18_in1k_*_manifest.json (60 KD runs + 6 no-transfer runs from
kd_r18_converge.py), results/pair_distances_r18.json, and the DINOv3 output of pair_distances.py.
Distances (pair distance = mean of the two sources' single-domain OTDD to the target):
- shared table: the team's DINOv3 OTDD table (kd_report.TEAM_OTDD; 100 images/class, noise floor subtracted)
- DINOv3 / ResNet-18: pair_distances.py on DINOv3 / ImageNet ResNet-18 features of the manifest's 50 images
  per class (no noise floor); these two are processed identically
Statistics: Spearman rho; p-values from all 720 relabelings of the six domains (runs that share a domain are not
independent), or from shuffling source pairs within each target for the model-agreement test.
"""
import argparse
import csv
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import kd_report as R
from kd_report import D, plt

REPO = Path(__file__).resolve().parent
RES = REPO / "results"
OUT = REPO / "kd_results" / "r18"
TCOL = dict(zip(D, ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]))  # Okabe-Ito
P1 = "r18_in1k_kd-vitb_T4_w0.5_src-{}+{}_man50_20ep_s0"
NONE = "r18_in1k_none_s0"
RUNS = [(a, b, t) for a, b in R.PAIRS for t in D if t not in (a, b)]
PERMS = list(itertools.permutations(range(6)))
DIST_LABEL = {"team": "Shared table (DINOv3)", "dino": "pair_distances.py, DINOv3",
              "r18": "pair_distances.py, ResNet-18"}


# ---------------------------------------------------------------- features
def features(manifest):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    import kd_common as K
    out = RES / "features_resnet18_in1k_man50.pt"
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m = m.cuda().eval().to(memory_format=torch.channels_last)
    man = json.loads(Path(manifest).read_text())["domains"]
    feats = {}
    with torch.no_grad():
        for d in D:
            xs, ys = [], []
            for x, y in K.test_loader([(p_, int(y_)) for p_, y_ in man[d]["train"]]):
                xs.append(m(K.norm(x.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)).float().cpu())
                ys.append(y)
            feats[d] = (torch.cat(xs), torch.cat(ys))
            K.log(f"{d}: {tuple(feats[d][0].shape)}")
    torch.save(feats, out)
    K.log(f"saved {out}")


# ---------------------------------------------------------------- loading
def conv_path(name, t):
    return RES / f"converge_{name}_to-{t}_manifest.json"


def load_runs():
    base = {t: json.loads(conv_path(NONE, t).read_text()) for t in D}
    rows = []
    for a, b, t in RUNS:
        j = json.loads(conv_path(P1.format(a, b), t).read_text())
        rows.append({"source_a": a, "source_b": b, "target": t, "converged_at": j["converged_at"],
                     "plateau_acc": round(j["plateau"], 2), "start_acc": round(j["curve"][0][1], 2),
                     "stopped_at": j["stopped_at"], "hit_cap": j["stopped_at"] >= 10 * j["steps_per_epoch"],
                     "no_transfer_step": base[t]["converged_at"],
                     "speedup": round(base[t]["converged_at"] / j["converged_at"], 3)})
    return base, rows


def matrix(rows):
    M = {a: {b: 0.0 for b in D} for a in D}
    for r in rows:
        M[r["source_1"]][r["target"]] = float(r["s1_otdd"])
        M[r["source_2"]][r["target"]] = float(r["s2_otdd"])
    return M


def dinov3_kd_runs():
    out = {}
    for a, b, t in RUNS:
        f = conv_path(f"kd-vitb_dinov3_src-{a}+{b}_T4_w0.5_s0", t)
        if f.exists():
            j = json.loads(f.read_text())
            out[(a, b, t)] = {"converged_at": j["converged_at"], "plateau_acc": j["plateau"]}
    return out


# ---------------------------------------------------------------- statistics
def rho(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def pm(M, a, b, t):
    return (M[a][t] + M[b][t]) / 2


def agreement(M1, M2):
    cells = [(a, b) for a in D for b in D if a != b]

    def stats(N):
        return (rho([M1[a][b] for a, b in cells], [N[a][b] for a, b in cells]),
                rho([pm(M1, *r) for r in RUNS], [pm(N, *r) for r in RUNS]))

    obs = stats(M2)
    null = np.array([stats({a: {b: M2[D[p[D.index(a)]]][D[p[D.index(b)]]] for b in D} for a in D}) for p in PERMS])
    return [(o, float((np.abs(null[:, i]) >= abs(o) - 1e-12).mean())) for i, o in enumerate(obs)]


def same_sources(r18, dino, key, n=20000):
    per, xs, ys = {}, {}, {}
    for t in D:
        ks = [(a, b) for a, b in R.PAIRS if t not in (a, b) and (a, b, t) in dino]
        xs[t] = np.array([r18[(a, b, t)][key] for a, b in ks], float)
        ys[t] = np.array([dino[(a, b, t)][key] for a, b in ks], float)
        per[t] = rho(xs[t], ys[t]) if np.ptp(xs[t]) and np.ptp(ys[t]) else float("nan")
    ok = [t for t in D if not np.isnan(per[t])]
    obs = float(np.mean([per[t] for t in ok]))
    rng = np.random.default_rng(0)
    null = np.array([np.mean([rho(xs[t], rng.permutation(ys[t])) for t in ok]) for _ in range(n)])
    return per, obs, float((np.abs(null) >= abs(obs) - 1e-12).mean())


# ---------------------------------------------------------------- report
def figure(rows, tests):
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharey="row")
    rng = np.random.default_rng(0)
    for col, (dn, key, lab) in enumerate((("team", "otdd_team", "OTDD, shared DINOv3 table (mean of the two sources)"),
                                           ("r18", "otdd_r18", "OTDD, ResNet-18 features (mean of the two sources)"))):
        for ri, (k, ylab) in enumerate((("converged_at", "Convergence step on the target (batch 64)"),
                                        ("plateau_acc", "Best target test accuracy (%)"))):
            ax = axs[ri, col]
            for t in D:
                pts = [r for r in rows if r["target"] == t]
                y = [r[k] + (rng.uniform(-25, 25) if k == "converged_at" else 0) for r in pts]
                ax.scatter([r[key] for r in pts], y, s=46, color=TCOL[t], edgecolor="white", linewidth=0.8,
                           label=t, zorder=3)
            s = tests[(dn, k)]
            ax.set_title(f"within target ρ = {s['within']:+.2f} (p = {R.pval(s['p_within'])})\n"
                         f"pooled ρ = {s['pooled']:+.2f} (p = {R.pval(s['p_pooled'])})", loc="left", fontsize=10.5)
            if ri == 1:
                ax.set_xlabel(lab)
            if col == 0:
                ax.set_ylabel(ylab)
    axs[0, 1].legend(title="Target", fontsize=9, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("ResNet-18 (ImageNet-pretrained) KD students: source–target distance and adaptation\n"
                 "One dot per (source pair → target) run, n = 60; convergence steps jittered by ±25 for visibility "
                 "(evaluated every 100 steps)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    R.save(fig, OUT, "fig_r18_distance_vs_convergence")


def report(dinov3_csv):
    OUT.mkdir(parents=True, exist_ok=True)
    base, rows = load_runs()
    r18_pairs = json.loads((RES / "pair_distances_r18.json").read_text())
    joint = {(r["source_1"], r["source_2"], r["target"]): r["joint_otdd"] for r in r18_pairs}
    M = {"team": R.TEAM_OTDD, "dino": matrix(list(csv.DictReader(open(dinov3_csv)))), "r18": matrix(r18_pairs)}
    for r in rows:
        a, b, t = r["source_a"], r["source_b"], r["target"]
        for k in M:
            r[f"otdd_{k}"] = round(pm(M[k], a, b, t), 3)
        r["otdd_r18_joint"] = joint[(a, b, t)]

    with open(OUT / "r18_converge.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy(RES / "pair_distances_r18.csv", OUT / "pair_distances_r18.csv")
    runs_dir = OUT / "converge_runs"
    runs_dir.mkdir(exist_ok=True)
    for a, b, t in RUNS:
        shutil.copy(conv_path(P1.format(a, b), t), runs_dir)
    for t in D:
        shutil.copy(conv_path(NONE, t), runs_dir)

    tests = {(dn, k): R.pair_tests(rows, k, M[dn]) for dn in M for k in ("converged_at", "plateau_acc", "speedup")}
    figure(rows, tests)

    med = lambda t, k: float(np.median([r[k] for r in rows if r["target"] == t]))
    md = ["# ResNet-18 ablation: ImageNet-pretrained student, two source domains", "",
          "## Setup", "",
          "- **Phase 1** (`kd_r18_train.py`): torchvision ResNet-18 (ImageNet weights) with a new 345-way head, "
          "distilled from the DINOv3 ViT-B source teacher of each image's domain (KD, T = 4, weight 0.5) on two "
          "source domains; the shared manifest's 50 images per class per domain; AdamW (backbone 1e-4, head "
          "1e-3, weight decay 0.05), batch 64, 100-step warm-up then constant learning rate, 20 epochs. "
          "15 source pairs.",
          "- **Phase 2** (`kd_r18_converge.py`): the shared convergence protocol of `kd_converge.py` on each of "
          "the four held-out targets (60 runs). **No transfer**: the same ImageNet ResNet-18 and head trained "
          "directly on the target (6 runs).",
          "- **Speedup** = no-transfer convergence step ÷ KD convergence step (> 1: KD converges sooner).",
          "- **Distance**: the OTDD of a source pair to a target is the mean of the two sources' single-domain "
          "OTDD. Three versions: the shared DINOv3 table (100 images/class, noise floor subtracted), and "
          "`pair_distances.py` (fine-tuning-results branch) on DINOv3 and on ImageNet ResNet-18 features of the "
          "manifest's 50 images/class (no noise floor). The last two are processed identically.",
          "- **Statistics**: Spearman ρ. Within target = mean of the six per-target ρ (10 runs each); pooled = "
          "all 60 runs. p-values from all 720 relabelings of the six domains, because runs that share a domain "
          "are not independent. One seed.", "",
          "## 1. KD vs no transfer", "",
          "Median and range over the 10 source pairs that leave each target out.", ""]
    trows = []
    for t in D:
        sp = [r["speedup"] for r in rows if r["target"] == t]
        trows.append([t, base[t]["converged_at"], f"{med(t, 'converged_at'):.0f}",
                      f"{np.median(sp):.2f}× ({min(sp):.2f}–{max(sp):.2f})", f"{base[t]['plateau']:.1f}",
                      f"{med(t, 'plateau_acc'):.1f}", f"{sum(r['hit_cap'] for r in rows if r['target'] == t)}/10"])
    md += R.table(["Target", "No-transfer convergence step", "KD median step", "Speedup, median (range)",
                   "No-transfer best accuracy (%)", "KD median best accuracy (%)", "KD runs at the 10-epoch cap"],
                  trows, numeric=False)
    md += ["", "## 2. Distance and adaptation", "",
           "Spearman ρ between the source pair's distance to the target and each run's outcome. Within a target "
           "the no-transfer step is a constant, so the within-target ρ of the speedup is that of the "
           "convergence step with the opposite sign.", ""]
    srows = []
    for dn in M:
        for k, kl in (("converged_at", "convergence step"), ("plateau_acc", "best accuracy"), ("speedup", "speedup")):
            s = tests[(dn, k)]
            srows.append([DIST_LABEL[dn], kl, f"{s['within']:+.2f}", R.pval(s["p_within"]), f"{s['pooled']:+.2f}",
                          R.pval(s["p_pooled"])])
    md += R.table(["Distance", "Outcome", "Within-target ρ", "p", "Pooled ρ", "p"], srows, numeric=False)
    md += ["", "Per-target ρ, convergence step vs distance: " + "; ".join(
        f"{DIST_LABEL[dn]}: " + ", ".join(f"{t} {v:+.2f}" for t, v in tests[(dn, 'converged_at')]['per'].items())
        for dn in ("team", "r18")) + ".", "",
           "![Distance vs convergence](fig_r18_distance_vs_convergence.png)", "",
           "*Convergence step (top) and best target accuracy (bottom) against the distance of the source pair to the "
           "target, with the shared DINOv3 table (left) and ResNet-18 features (right).*", "",
           "## 3. Agreement of the distances", "",
           "Spearman ρ between two distance tables, over the 30 ordered single-domain cells and over the 60 "
           "(source pair → target) runs.", ""]
    rows3 = []
    for k1, k2 in (("dino", "r18"), ("team", "r18"), ("team", "dino")):
        (c, pc), (r60, p60) = agreement(M[k1], M[k2])
        rows3.append([f"{DIST_LABEL[k1]} vs {DIST_LABEL[k2]}", f"{c:+.2f}", R.pval(pc), f"{r60:+.2f}", R.pval(p60)])
    md += R.table(["Comparison", "ρ, 30 cells", "p", "ρ, 60 runs", "p"], rows3, numeric=False)
    diff = [M["team"][a][b] - M["dino"][a][b] for a in D for b in D if a != b]
    jr = rho([r["otdd_r18"] for r in rows], [r["otdd_r18_joint"] for r in rows])
    md += ["", f"The shared table differs from the `pair_distances.py` DINOv3 values by a near-constant offset "
               f"(mean {np.mean(diff):+.2f}, SD {np.std(diff):.2f} per cell), so the noise-floor subtraction and the "
               f"100 vs 50 images per class change the values but hardly their order. For ResNet-18, the mean of "
               f"the two single-source distances and the pooled (joint) OTDD of `pair_distances.py` agree with "
               f"ρ = {jr:+.2f} over the 60 runs.", ""]
    dino = dinov3_kd_runs()
    r18 = {(r["source_a"], r["source_b"], r["target"]): r for r in rows}
    md += ["## 4. Do ResNet-18 and DINOv3 favour the same source pairs?", "",
           f"Per target, Spearman ρ between the ResNet-18 and DINOv3 ViT-S KD runs (shared protocol, shared manifest; "
           f"n = {len(dino)} matched runs) over the 10 source pairs. p from shuffling the source pairs within "
           f"each target (20,000 shuffles) for the mean of the six per-target ρ.", ""]
    rows4 = []
    for key, kl in (("converged_at", "convergence step"), ("plateau_acc", "best accuracy")):
        per, obs, p = same_sources(r18, dino, key)
        rows4.append([kl] + [f"{per[t]:+.2f}" for t in D] + [f"{obs:+.2f}", R.pval(p)])
    md += R.table(["Outcome"] + D + ["Mean ρ", "p"], rows4, numeric=False)
    md += ["", "## Caveats", "",
           "- One seed; one no-transfer run per target.",
           "- Accuracy is evaluated every 100 steps, so convergence steps within a target take few distinct values.",
           "- KD runs that stop at the 10-epoch cap (mostly quickdraw) have an underestimated convergence step.",
           "- Six domains: the correlations describe trends across a small set of domains.", "",
           "## Single-domain OTDD, ResNet-18 features (row = source, column = target)", ""]
    md += R.table(["Source \\ target"] + D, [[a] + [f"{M['r18'][a][b]:.2f}" if a != b else "–" for b in D] for a in D],
                  numeric=False)
    md += ["", "## Files", "",
           "- `fig_r18_distance_vs_convergence.png/.svg`: the figure in Section 2.",
           "- `r18_converge.csv`: one row per KD run (source pair, target, convergence step, best and starting "
           "accuracy, stopping step, 10-epoch-cap flag, no-transfer step, speedup, the three distances and the "
           "joint ResNet-18 OTDD).",
           "- `pair_distances_r18.csv`: output of `pair_distances.py` on ResNet-18 features.",
           "- `converge_runs/`: the full accuracy curve of every run (60 KD, 6 no transfer)."]
    (OUT / "RESULTS_R18.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {OUT}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--manifest", required=True)
    r = sub.add_parser("report")
    r.add_argument("--dinov3-distances", required=True, help="pair_distances.py CSV on DINOv3 features")
    a = p.parse_args()
    features(a.manifest) if a.cmd == "features" else report(a.dinov3_distances)


if __name__ == "__main__":
    main()
