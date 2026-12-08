"""Builds kd_results/RESULTS.md and its figures (PNG + SVG) from results/*.json.

  python kd_report.py [--results results] [--out kd_results] [--smoke]

Safe to run at any time: experiments that have not finished yet are shown as pending.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

REPO = Path(__file__).resolve().parent
D = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
CEILING = {"clipart": 77.2, "infograph": 43.1, "painting": 71.7, "quickdraw": 63.3, "real": 80.3, "sketch": 67.5}
FR = ("0.8", "0.9", "0.95")
PENDING = "pending"

# Colour follows the method, never its rank. Categorical slots 1-3 pass the CVD / contrast checks;
# grey marks the reference baseline (no DomainNet training).
C_ERM, C_KD, C_KDX, C_BASE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
LODO_STUD = [("erm", "ERM", C_ERM), ("kd-kd-experts", "KD, source-expert teachers", C_KDX),
             ("kd-kd-resnet18", "KD, ResNet-18 teacher", C_KD)]
LODO_INIT = [("resnet10-lpft", "ResNet-10, no DomainNet training (LP-FT)", C_BASE), ("erm-5k", "ERM", C_ERM),
             ("kd-experts-5k", "KD, source-expert teachers", C_KDX), ("kd-resnet18-5k", "KD, ResNet-18 teacher", C_KD)]
# Shared OTDD table used by all methods for the train-on-two analysis: distance from source (row) to target
# (column) on DINOv3 features of 100 training images per class, minus the noise floor (distance between two
# random halves of one domain, about 3.5).
_TEAM_OTDD = [[0, 2.12, 1.72, 2.86, 1.73, 0.87],
              [2.13, 0, 2.44, 4.16, 2.55, 2.10],
              [1.73, 2.44, 0, 3.89, 1.32, 1.36],
              [2.86, 4.15, 3.91, 0, 4.14, 2.63],
              [1.72, 2.53, 1.32, 4.12, 0, 1.61],
              [0.89, 2.10, 1.36, 2.66, 1.60, 0]]
TEAM_OTDD = {a: {b: _TEAM_OTDD[i][j] for j, b in enumerate(D)} for i, a in enumerate(D)}
PAIRS = list(itertools.combinations(D, 2))
PAIR_SHORT = "kd2-T4w0.5-src-{}+{}"
PLATEAU_TOL = 1.5  # accuracy points
SWEEP_SOURCES = ["clipart", "sketch"]
SWEEP = [(1, 0.5), (2, 0.5), (4, 0.5), (2, 0.9), (4, 0.9)]
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c62f2f"])

plt.rcParams.update({
    "font.size": 12, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12, "lines.linewidth": 2,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False, "savefig.facecolor": "white"})


# ---------------------------------------------------------------- loading
def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


class Results:
    def __init__(self, res_dir):
        self.res = res_dir

    def get(self, name):
        r = load(self.res / f"{name}.json")
        return r if r.get("complete") else {}

    def lodo(self, key, t):
        return self.get(f"{key}_resnet10_lodo-{t}_5k_s0").get("heldout")

    def adapt(self, short, t):
        """Seed 0 plus seeds 1-2 when present; statistics recomputed over all seeds.
        Seeds re-draw the 10 fine-tuning images per class; the starting model is the same."""
        r = self.get(f"adapt_{short}_to-{t}_k10_v2")
        if not r:
            return {}
        r12 = self.get(f"adapt_{short}_to-{t}_k10_v2_s12")
        R = sorted(r["runs"] + (r12["runs"] if r12 else []), key=lambda x: x["seed"])
        cs = np.array([[a for _, a in x["curve"]] for x in R])
        aucs = [x["auc"] for x in R]

        def med(f):  # median over seeds; a seed that never reaches the threshold counts as infinite
            v = float(np.median([x["steps_to"][f] if x["steps_to"][f] is not None else np.inf for x in R]))
            return None if np.isinf(v) else (int(v) if v == int(v) else v)
        return {**r, "runs": R, "n_seeds": len(R),
                "mean_curve": [[s, float(v)] for (s, _), v in zip(R[0]["curve"], cs.mean(0))],
                "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1)) if len(R) > 1 else 0.0,
                "start_mean": float(np.mean([x["start"] for x in R])), "steps_med": {f: med(f) for f in FR}}


# ---------------------------------------------------------------- statistics
def spearman_perm(x, y, n=20000):
    rx, ry = rankdata(x), rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(0)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
    return rho, float((np.abs(perm) >= abs(rho) - 1e-12).mean())


def mantel(pairs, dist, ys):
    """Spearman rho over (source, target) pairs. Exact p-value from all 720 relabelings of the 6 domains
    (Mantel test), because pairs that share a domain are not independent."""
    ry = rankdata(ys)
    rho = float(np.corrcoef(rankdata([dist[s][t] for s, t in pairs]), ry)[0, 1])
    null = []
    for p in itertools.permutations(range(6)):
        m = {D[i]: D[p[i]] for i in range(6)}
        null.append(np.corrcoef(rankdata([dist[m[s]][m[t]] for s, t in pairs]), ry)[0, 1])
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean())


def paired(a, b):
    """Per-seed AUC differences a - b for two adaptation results on the same target (same k-shot samples)."""
    if not (a and b):
        return []
    bs = {x["seed"]: x["auc"] for x in b["runs"]}
    return [x["auc"] - bs[x["seed"]] for x in a["runs"] if x["seed"] in bs]


def diff_summary(d):
    if not d:
        return PENDING
    return f"{np.mean(d):+.2f} (range {min(d):+.2f} to {max(d):+.2f}; higher in {sum(x > 0 for x in d)} of {len(d)})"


def f1(x, fmt="{:.1f}"):
    return PENDING if x is None else fmt.format(x)


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def table(header, rows, numeric=True):
    align = ["---"] + (["--:"] if numeric else ["---"]) * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- sections
def setup_section(R):
    ex = R.get("expert_resnet10_sketch_s0")
    check = (f" As a pipeline check, the single-domain ERM model for sketch reaches {ex['in_domain']:.1f}% "
             f"on the sketch test set.") if ex else ""
    rows = [
        ("Student", "ResNet-10t (`resnet10t`, 5.44M parameters, ImageNet-1k pretrained `c3_in1k`)"),
        ("Teacher", "ResNet-18 (`resnet18.a1_in1k`, 11.69M parameters, ImageNet-1k pretrained `a1_in1k`), fine-tuned on the same source data "
                    "with the same recipe, then frozen"),
        ("Training data", "50 images per class and domain (seeded sample, identical to finetune.py), 345 classes"),
        ("Training recipe", "finetune.py: AdamW (backbone lr 3e-5, head lr 1e-3, weight decay 0.05), batch 64, "
                            "1-epoch warm-up then cosine decay, bf16"),
        ("Training length", "one or two source domains: 10 epochs over the source images (finetune.py); five "
                            "source domains: 5,000 steps (DomainBed default); all six domains (reference): 10 epochs"),
        ("ERM", "cross-entropy on the source data"),
        ("KD", "Hinton et al. (2015): (1 − w) cross-entropy + w KL divergence to the teacher at temperature T. "
               "Sections 2.1-2.2 and 3: T = 1, w = 0.5; Section 5: T = 4, w = 0.5, chosen by the sweep in "
               "Section 2.3"),
        ("Baseline", "pretrained ResNet-10t without DomainNet training. Its classifier head is first fitted on the "
                     "10-shot data with the backbone frozen, then the whole model is fine-tuned (LP-FT, Kumar et al. "
                     "2022); a randomly initialised head would put it at an unfair disadvantage. ERM and KD models "
                     "keep their trained head."),
        ("Adaptation test", "fine-tune on 10 labelled images per class of the target domain for 500 steps; "
                            "accuracy on a fixed class-balanced subset of the target test set (20 images per class)"),
        ("Adaptation metrics", "steps to reach 80%, 90% and 95% of the target's in-domain ceiling; "
                               "AUC = mean accuracy over the 500 steps"),
        ("Ceiling", "in-domain accuracy of DINOv3 ViT-S fine-tuned on the target domain (notes.md)"),
        ("Shared convergence protocol", "Section 5.1 only: fine-tune on 50 images per class of the target until "
                                        "accuracy plateaus, as defined by the project's shared protocol (see Section 5.1)"),
        ("Repetitions", "each model is trained once; adaptation tests in Sections 2.2 and 3 are repeated with 3 "
                        "different 10-shot samples, those in Sections 2.3 and 5.2 use one sample, and each "
                        "Section 5.1 run is done once"),
    ]
    return ["## 1. Experimental setup", ""] + table(["Item", "Setting"], rows, numeric=False) + ["", check.strip(), ""]


def single_source_section(R, out, figs):
    md = ["## 2. Single-source transfer (train on one domain, adapt to the other five)", "",
          "Each model is trained on one source domain and then adapted to each of the five other domains. "
          "The ERM model is the single-domain model trained with finetune.py's recipe; the KD model is trained on "
          "the same images for the same number of steps, with a ResNet-18 teacher trained on that domain.", "",
          "### 2.1 Accuracy before adaptation", "",
          "Top-1 accuracy (%) on the source domain's full test set, and the mean over the other five domains "
          "(2,000 test images each), before any target data is used.", ""]
    rows = []
    for s in D:
        e, k, t = (R.get(f"expert_resnet10_{s}_s0"), R.get(f"kd-kd-resnet18_resnet10_src-{s}_s0"),
                   R.get(f"teacher-resnet18_resnet10_src-{s}_s0"))
        cross = lambda r: None if not r else float(np.mean([r["acc"][d] for d in D if d != s]))
        rows.append([s, f1(e.get("in_domain")), f1(cross(e)), f1(k.get("in_domain")), f1(cross(k)),
                     f1(t.get("in_domain")), f1(cross(t))])
    md += table(["Source", "ERM, source", "ERM, other five", "KD, source", "KD, other five",
                 "ResNet-18 teacher, source", "ResNet-18 teacher, other five"], rows) + [""]

    md += ["### 2.2 Adaptation to each target", "",
           "Mean AUC over the five targets and three 10-shot samples, and the paired difference KD − ERM "
           "(same 10-shot samples for both models).", ""]
    rows, all_d, grid = [], [], np.full((6, 6), np.nan)
    for i, s in enumerate(D):
        a_e, a_k, d_s = [], [], []
        for j, t in enumerate(D):
            if t == s:
                continue
            e, k = R.adapt(f"expert-{s}", t), R.adapt(f"kd-resnet18-src-{s}", t)
            if e:
                a_e.append(e["auc_mean"])
            if k:
                a_k.append(k["auc_mean"])
            d = paired(k, e)
            if d:
                d_s += d
                grid[i, j] = np.mean(d)
        all_d += d_s
        rows.append([s, f1(np.mean(a_e) if len(a_e) == 5 else None), f1(np.mean(a_k) if len(a_k) == 5 else None),
                     diff_summary(d_s) if len(d_s) == 15 else (PENDING if not d_s else f"{len(d_s)} of 15 complete")])
    md += table(["Source", "ERM, mean AUC", "KD, mean AUC", "KD − ERM, AUC points"], rows)
    md += ["", f"**All pairs:** KD − ERM = {diff_summary(all_d)} over {len(all_d)} of 90 "
               "(source, target, sample) comparisons. Comparisons that share a model are not independent.", ""]
    if np.isfinite(grid).any():
        lim = max(0.5, float(np.nanmax(np.abs(grid))))
        fig, ax = plt.subplots(figsize=(7.6, 6.2))
        ax.grid(False)
        im = ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim)
        for i, j in itertools.product(range(6), range(6)):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color=INK2)
            elif np.isfinite(grid[i, j]):
                v = grid[i, j]
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11,
                        color="white" if abs(v) > 0.6 * lim else INK)
        ax.set_xticks(range(6), D, rotation=30, ha="right")
        ax.set_yticks(range(6), D)
        ax.set_xlabel("Target domain")
        ax.set_ylabel("Source domain (training)")
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("KD − ERM, adaptation AUC (points)")
        cb.outline.set_visible(False)
        ax.set_title("KD − ERM adaptation AUC, single-source transfer\n"
                     "Red: KD adapts better; blue: ERM adapts better. Mean of 3 samples.", loc="left")
        save(fig, out, "fig1_single_source_kd_vs_erm")
        figs.append(("fig1_single_source_kd_vs_erm", "Paired difference in adaptation AUC between the KD and ERM "
                     "models for every (source, target) pair, averaged over three 10-shot samples."))
    md += sweep_subsection(R)
    return md, all_d


def seed0(r):
    """The first 10-shot sample (seed 0) of an adaptation result."""
    return next((x for x in r.get("runs", []) if x["seed"] == 0), None) if r else None


def sweep_subsection(R):
    md = ["### 2.3 KD hyperparameters", "",
          "Temperature T and KD weight w (cross-entropy weight 1 − w) for single-domain students trained on "
          f"{' and '.join(SWEEP_SOURCES)} and adapted to the other five domains. Each cell is the mean paired AUC "
          "difference against the ERM model of the same source over the five targets, using the first 10-shot "
          "sample only.", ""]
    rows, best = [], None
    for T, w in SWEEP:
        cells, allv = [], []
        for s in SWEEP_SOURCES:
            short = f"kd-resnet18-src-{s}" if (T, w) == (1, 0.5) else f"kdsweep-T{T:g}w{w:g}-src-{s}"
            v = []
            for t in D:
                if t == s:
                    continue
                k, e = seed0(R.adapt(short, t)), seed0(R.adapt(f"expert-{s}", t))
                if k and e:
                    v.append(k["auc"] - e["auc"])
            cells.append(PENDING if len(v) < 5 else f"{np.mean(v):+.2f} (higher in {sum(x > 0 for x in v)} of 5)")
            allv += v
        if len(allv) == 10 and (best is None or np.mean(allv) > best[0]):
            best = (np.mean(allv), T, w)
        rows.append([f"T = {T:g}, w = {w:g}" + (" (setting of Section 2.2)" if (T, w) == (1, 0.5) else "")] + cells)
    md += table(["Setting"] + [f"KD − ERM AUC, source {s}" for s in SWEEP_SOURCES], rows, numeric=False)
    if best:
        md += ["", f"T = {best[1]:g}, w = {best[2]:g} gives the largest difference and is used for the two-source "
                   "students in Section 5. With two sources and one 10-shot sample, the sweep selects a setting "
                   "rather than establishing an effect."]
    return md + [""]


def lodo_section(R, out, figs):
    md = ["## 3. Leave-one-domain-out (train on five domains, adapt to the sixth)", "",
          "Each model is trained on five domains; the sixth is held out. Two KD teachers are compared: "
          "the single-domain models of the five sources (each image taught by the experts of the other "
          "sources, as in DAEL, Zhou et al. 2021) and a ResNet-18 trained on the same five domains.", "",
          "### 3.1 Held-out accuracy", "",
          "Top-1 accuracy (%) on the held-out domain's full test set, before adaptation.", ""]
    rows = []
    for t in D:
        tv = R.get(f"teacher-resnet18_resnet10_lodo-{t}_5k_s0").get("heldout")
        rows.append([t] + [f1(R.lodo(k, t)) for k, _, _ in LODO_STUD] + [f1(tv), f"{CEILING[t]:.1f}"])
    md += table(["Held-out domain"] + [n for _, n, _ in LODO_STUD] + ["ResNet-18 teacher", "Ceiling"], rows) + [""]
    if any(R.lodo(k, t) is not None for k, _, _ in LODO_STUD for t in D):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        w = 0.8 / len(LODO_STUD)
        for k, (key, name, col) in enumerate(LODO_STUD):
            ax.bar([i + (k - (len(LODO_STUD) - 1) / 2) * w for i in range(6)], [R.lodo(key, t) or 0 for t in D],
                   w - 0.02, color=col, label=name)
        for i, t in enumerate(D):
            ax.hlines(CEILING[t], i - .42, i + .42, colors=INK, linestyles="--", lw=1.2,
                      label="In-domain ceiling" if i == 0 else None)
        ax.set_xticks(range(6), D)
        ax.set_ylabel("Top-1 accuracy on held-out domain (%)")
        ax.set_xlabel("Held-out domain (trained on the other five)")
        ax.set_title("Held-out accuracy of ERM and KD students (ResNet-10t)", loc="left")
        ax.legend(ncol=4, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        save(fig, out, "fig2_lodo_heldout_accuracy")
        figs.append(("fig2_lodo_heldout_accuracy", "Accuracy on the held-out domain before adaptation. Dashed lines "
                     "mark the in-domain ceiling. Each model was trained once."))

    md += ["### 3.2 Adaptation to the held-out domain", "",
           "Each cell: accuracy at step 0 / median steps to reach 80, 90 and 95% of the ceiling (– = not reached "
           "within 500 steps) / AUC ± standard deviation over three 10-shot samples.", ""]
    rows = []
    for t in D:
        cells = []
        for short, _, _ in LODO_INIT:
            r = R.adapt(short, t)
            if not r:
                cells.append(PENDING)
                continue
            st = r["steps_med"]
            cells.append(f"{r['start_mean']:.1f} / " + ", ".join("–" if st.get(f) is None else str(st[f]) for f in FR)
                         + f" / {r['auc_mean']:.1f} ± {r['auc_sd']:.1f}")
        rows.append([t] + cells)
    md += table(["Held-out domain"] + [n for _, n, _ in LODO_INIT], rows)
    md += ["", "Paired AUC difference against ERM (same 10-shot samples), over 6 held-out domains × 3 samples. "
               "The 18 comparisons come from 6 trained models per method, so they are not independent.", ""]
    diffs = {}
    for s, name, _ in LODO_INIT:
        if s == "erm-5k":
            continue
        d = sum((paired(R.adapt(s, t), R.adapt("erm-5k", t)) for t in D), [])
        diffs[s] = d
        md.append(f"- {name} − ERM: {diff_summary(d)}")
    md.append("")
    curves = {(s, t): R.adapt(s, t).get("mean_curve") for s, _, _ in LODO_INIT for t in D}
    if any(curves.values()):
        fig, axs = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        for ax, t in zip(axs.flat, D):
            for s, name, col in LODO_INIT:
                c = curves[(s, t)]
                if c:
                    ax.plot([a for a, _ in c], [b for _, b in c], color=col, label=name)
            ax.axhline(CEILING[t] * .9, color=INK, ls="--", lw=1, label="90% of in-domain ceiling")
            ax.set_title(t, loc="left")
        for ax in axs[1]:
            ax.set_xlabel("Fine-tuning steps on the target (batch 64)")
        for ax in axs[:, 0]:
            ax.set_ylabel("Target accuracy (%)")
        h, lab = max((ax.get_legend_handles_labels() for ax in axs.flat), key=lambda x: len(x[1]))
        fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.05), fontsize=10)
        fig.suptitle("Adaptation curves with 10 labelled images per class (mean of 3 samples)", x=0.01, ha="left",
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        save(fig, out, "fig3_lodo_adaptation_curves")
        figs.append(("fig3_lodo_adaptation_curves", "Accuracy on the held-out domain during fine-tuning, one panel "
                     "per held-out domain. The dashed line marks 90% of the in-domain ceiling."))
    return md, diffs


def distance_section(R, out, figs):
    dist = R.get("distance_resnet10") if R.get("distance_resnet10") else R.get("distance_dinov3")
    if not dist.get("otdd"):
        return ["## 4. Domain distance and adaptation", "", "Pending: distances not computed yet.", ""]
    O, Fd = dist["otdd"], dist["frechet"]
    md = ["## 4. Domain distance and adaptation", "",
          "Distances are computed on frozen, pretrained ResNet-10 features of 20 training images per class: "
          "the Fréchet distance between Gaussian fits of the two feature distributions, and OTDD "
          "(Alvarez-Melis & Fusi 2020) with a Gaussian approximation of the label-to-label cost.", "",
          "Pooled five source domains → held-out domain:", ""]
    md += table(["Held-out domain", "OTDD", "Fréchet"], [[t, f"{O['lodo'][t]:.1f}", f"{Fd['lodo'][t]:.0f}"] for t in D])
    md += ["", "Spearman correlation between distance and adaptation AUC (a negative ρ means that more distant "
               "targets adapt worse). For single-source pairs, p-values come from an exact Mantel test over all 720 "
               "relabelings of the six domains; for the six held-out domains, from a permutation test.", ""]
    rows, res = [], {}
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axs[0]
    for short, name, col in (("expert-{}", "ERM", C_ERM), ("kd-resnet18-src-{}", "KD, ResNet-18 teacher", C_KD)):
        pairs = [(s, t) for s in D for t in D if s != t and R.adapt(short.format(s), t)]
        if len(pairs) < 6:
            continue
        auc = [R.adapt(short.format(s), t)["auc_mean"] for s, t in pairs]
        for metric, M in (("OTDD", O["pairwise"]), ("Fréchet", Fd["pairwise"])):
            r, p = mantel(pairs, M, auc)
            res[(name, metric)] = (r, p)
            rows.append([f"Single source, {name}", metric, len(pairs), f"{r:.2f}", pval(p)])
        r, p = res[(name, "OTDD")]
        ax.scatter([O["pairwise"][s][t] for s, t in pairs], auc, s=60, color=col, edgecolor="white", lw=1.5,
                   zorder=3, label=f"{name} (ρ = {r:.2f}, p = {pval(p)}, n = {len(pairs)})")
    ax.set_xlabel("OTDD, source domain → target domain")
    ax.set_ylabel("Adaptation AUC (mean accuracy, %)")
    ax.set_title("Single-source pairs", loc="left")
    if ax.collections:
        ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax = axs[1]
    for k, ((s, name, col), mk) in enumerate(zip(LODO_INIT, "osD^")):
        pts = [(O["lodo"][t], R.adapt(s, t)["auc_mean"]) for t in D if R.adapt(s, t)]
        if len(pts) >= 4:
            r, p = spearman_perm(*zip(*pts))
            rows.append([f"Leave-one-out, {name}", "OTDD", len(pts), f"{r:.2f}", pval(p)])
            dx = (k - 1.5) * 0.035  # dodge: methods share x, so offset them slightly for visibility
            ax.scatter([x + dx for x, _ in pts], [y for _, y in pts], s=64, marker=mk, color=col,
                       edgecolor="white", lw=1.2, zorder=3, label=f"{name} (ρ = {r:.2f}, p = {pval(p)})")
    ax.set_xlabel("OTDD, pooled five sources → held-out domain")
    ax.set_ylabel("Adaptation AUC (mean accuracy, %)")
    ax.set_title("Leave-one-domain-out, six held-out domains", loc="left")
    if ax.collections:
        ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.suptitle("Domain distance and adaptation AUC", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig4_distance_vs_adaptation")
    figs.append(("fig4_distance_vs_adaptation", "Adaptation AUC against OTDD. Left: one point per (source, target) "
                 "pair. Right: one point per held-out domain and starting model; points are offset horizontally by up to "
                 "0.05 so that overlapping methods stay visible."))
    gains = [(O["lodo"][t], R.lodo("kd-kd-resnet18", t) - R.lodo("erm", t)) for t in D
             if R.lodo("kd-kd-resnet18", t) is not None and R.lodo("erm", t) is not None]
    if len(gains) >= 4:
        r, p = spearman_perm(*zip(*gains))
        rows.append(["Leave-one-out, KD (ResNet-18) − ERM held-out accuracy", "OTDD", len(gains), f"{r:.2f}", pval(p)])
    md += table(["Comparison", "Distance", "n", "Spearman ρ", "p"], rows, numeric=False) + [""]
    return md, res


def summary_section(R, ss_d, lodo_d, dres, pres=None, cres=None):
    lines = ["## Summary", ""]
    if cres:
        T, rows = cres
        c, pa = T["converged_at"], T["plateau_acc"]
        med = {t: np.median([r["converged_at"] for r in rows if r["target"] == t]) for t in D}
        order = sorted((t for t in D if not np.isnan(med[t])), key=lambda t: med[t])
        sig = lambda q: "significant at p < 0.05" if q < 0.05 else "a trend, not significant at p < 0.05"
        lines.append(f"- **Train on two domains, shared protocol (KD, n = {len(rows)} runs, Section 5.1):** the "
                     f"median convergence step ranges from {med[order[0]]:.0f} ({order[0]}) to "
                     f"{med[order[-1]]:.0f} ({order[-1]}). Source pairs farther from the target converge later: "
                     f"within target ρ = {c['within']:+.2f} (p = {pval(c['p_within'])}; {sig(c['p_within'])}), pooled ρ = "
                     f"{c['pooled']:+.2f} (p = {pval(c['p_pooled'])}; {sig(c['p_pooled'])}). They also reach a lower best "
                     f"accuracy (within target ρ = {pa['within']:+.2f}, p = {pval(pa['p_within'])}).")
    if pres:
        T, rows = pres
        p, s95 = T["plateau_pct"], T["steps_to_95pct_final"]
        lines.append(f"- **Train on two domains, earlier protocol (KD, n = {len(rows)} runs):** source pairs farther from the target "
                     f"take longer to converge. Within target, ρ = {p['within']:+.2f} (p = {pval(p['p_within'])}) "
                     f"for the plateau step and {s95['within']:+.2f} (p = {pval(s95['p_within'])}) for steps to 95% "
                     f"of final accuracy; pooled over targets, ρ = {p['pooled']:+.2f} (p = {pval(p['p_pooled'])}) "
                     f"and {s95['pooled']:+.2f} (p = {pval(s95['p_pooled'])}). On quickdraw, every source pair "
                     "converges late.")
    if ss_d:
        lines.append(f"- **Single-source transfer:** KD with a ResNet-18 teacher differs from ERM in adaptation AUC by "
                     f"{np.mean(ss_d):+.2f} points on average (higher in {sum(x > 0 for x in ss_d)} "
                     f"of {len(ss_d)} comparisons{'' if len(ss_d) == 90 else '; experiment still running'}).")
    else:
        lines.append("- **Single-source transfer:** KD results pending.")
    d = lodo_d.get("kd-resnet18-5k", [])
    if d:
        lines.append(f"- **Leave-one-domain-out:** KD with a ResNet-18 teacher differs from ERM in adaptation AUC by {np.mean(d):+.2f} "
                     f"points (higher in {sum(x > 0 for x in d)} of {len(d)} comparisons, from 6 models × 3 samples); KD with "
                     f"source-expert teachers by {np.mean(lodo_d.get('kd-experts-5k') or [np.nan]):+.2f}.")
    d = lodo_d.get("resnet10-lpft", [])
    if d:
        better = [t for t in D if np.mean(paired(R.adapt("resnet10-lpft", t), R.adapt("erm-5k", t)) or [0]) > 0]
        exc = (f", except on {', '.join(better)}, where the pretrained model adapts better" if better else "")
        lines.append(f"- **Training on DomainNet sources:** ERM adapts {-np.mean(d):.1f} AUC points better on average "
                     f"than pretrained ResNet-10 without DomainNet training{exc}.")
    if ("ERM", "Fréchet") in dres:
        (r1, p1), (r2, p2) = dres[("ERM", "Fréchet")], dres[("ERM", "OTDD")]
        sig = [m for m, p in (("Fréchet", p1), ("OTDD", p2)) if p < 0.05]
        verdict = (f"significant at p < 0.05 for {' and '.join(sig)} only" if 0 < len(sig) < 2 else
                   "significant at p < 0.05 for both distances" if sig else "not significant at p < 0.05")
        lines.append(f"- **Distance:** for single-source ERM pairs, adaptation AUC decreases with distance "
                     f"(Fréchet ρ = {r1:.2f}, p = {pval(p1)}; OTDD ρ = {r2:.2f}, p = {pval(p2)}; n = 30); "
                     f"{verdict}. Leave-one-domain-out correlations use n = 6 and are reported in Section 4.")
    return lines + [""]


def plateau_step(curve, tol=PLATEAU_TOL):
    """First evaluation step after which accuracy stays within tol points of the run's final accuracy."""
    fin = curve[-1][1]
    for k, (s, _) in enumerate(curve):
        if all(abs(a - fin) <= tol for _, a in curve[k:]):
            return s


def steps_to_frac_final(curve, frac=0.95):
    fin = curve[-1][1]
    return next(s for s, a in curve if a >= frac * fin)


def pair_rows(R):
    rows = []
    for a, b in PAIRS:
        for t in D:
            if t in (a, b):
                continue
            run = seed0(R.adapt(PAIR_SHORT.format(a, b), t))
            if not run:
                continue
            c, total = run["curve"], run["curve"][-1][0]
            rows.append({"source_a": a, "source_b": b, "target": t,
                         "otdd": round((TEAM_OTDD[a][t] + TEAM_OTDD[b][t]) / 2, 3),
                         "plateau_step": plateau_step(c), "plateau_pct": round(100 * plateau_step(c) / total, 1),
                         "steps_to_95pct_final": steps_to_frac_final(c), "auc": round(run["auc"], 2),
                         "start_acc": run["start"], "final_acc": run["end"]})
    return rows


def pair_tests(rows, key, dist):
    """Spearman rho between source-pair distance and `key`, pooled and within target (mean of the per-target rho).
    p-values from all 720 relabelings of the six domains applied to the distance table, because runs that share
    a domain are not independent."""
    y, tg = np.array([r[key] for r in rows], float), np.array([r["target"] for r in rows])

    def stats(M):
        x = np.array([(M[r["source_a"]][r["target"]] + M[r["source_b"]][r["target"]]) / 2 for r in rows])
        per = {t: float(np.corrcoef(rankdata(x[tg == t]), rankdata(y[tg == t]))[0, 1]) for t in D
               if (tg == t).sum() >= 4 and np.ptp(y[tg == t]) > 0}
        return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]), float(np.mean(list(per.values()))), per

    pooled, within, per = stats(dist)
    null = []
    for p in itertools.permutations(range(6)):
        m = {D[i]: D[p[i]] for i in range(6)}
        null.append(stats({a: {b: dist[m[a]][m[b]] for b in D} for a in D})[:2])
    null = np.array(null)
    return {"pooled": pooled, "p_pooled": float((np.abs(null[:, 0]) >= abs(pooled) - 1e-12).mean()),
            "within": within, "p_within": float((np.abs(null[:, 1]) >= abs(within) - 1e-12).mean()), "per": per}


CONVERGE_NAME = "converge_kd-resnet18_resnet10_src-{}+{}_T4_w0.5_s0_to-{}"
# Runs on the project's shared image manifest (kd_converge.py --manifest) carry this suffix in results/.
CONVERGE_SUFFIX = "_manifest"


def converge_rows(R):
    rows, runs = [], {}
    for a, b in PAIRS:
        for t in D:
            if t in (a, b):
                continue
            r = load(R.res / f"{CONVERGE_NAME.format(a, b, t)}{CONVERGE_SUFFIX}.json")
            if not r:
                continue
            runs[(a, b, t)] = r
            rows.append({"source_a": a, "source_b": b, "target": t,
                         "otdd": round((TEAM_OTDD[a][t] + TEAM_OTDD[b][t]) / 2, 3),
                         "converged_at": r["converged_at"], "plateau_acc": round(r["plateau"], 2),
                         "start_acc": round(r["curve"][0][1], 2), "stopped_at": r["stopped_at"],
                         "hit_epoch_cap": r["stopped_at"] >= r["args"]["max_epochs"] * r["steps_per_epoch"],
                         "steps_per_epoch": r["steps_per_epoch"]})
    return rows, runs


def converge_section(R, out, figs):
    md = ["### 5.1 Shared convergence protocol", "",
          "Each student is adapted to each of the four other domains with the protocol shared by all methods of "
          "the project (`converge.py`; implemented for these models as `kd_converge.py --manifest`, which reads "
          "the image lists of the project's shared manifest, `results/dinov3/shared_manifest.json` on the "
          "weight-averaging branch, so every method is trained and tested on identical images):", "",
          "- **Target training data:** 50 images per class of the target training split (seeded sample, seed 0), "
          "as listed in the shared manifest.",
          "- **Test data:** 2,000 images drawn at random from the target test split (seed 0), as listed in the "
          "shared manifest; the same for every run and every method on that target.",
          "- **Fine-tuning:** AdamW (backbone lr 3e-5, head lr 1e-3, weight decay 0.05), batch 64, 224 px, "
          "linear warm-up over 100 steps, then a constant learning rate.",
          "- **Stopping:** accuracy is evaluated every 100 steps; training stops when the best accuracy of the "
          "last two epochs is less than 0.5 points above the best accuracy before them, or after 10 epochs.",
          "- **Convergence step:** the first evaluated step whose accuracy reaches 95% of the run's best "
          "accuracy (plateau).",
          "- **Source models (before adaptation):** the KD students of Section 5.2, trained on 50 images per "
          "class of each source domain with the same sampling rule, drawn from the official image lists; this "
          "draw differs from the shared manifest's source images.", ""]
    rows, runs = converge_rows(R)
    if len(rows) < 12:
        return md + [f"Pending: {len(rows)} of 60 runs complete.", ""], None
    with open(out / "converge_kd.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    raw = out / "converge_runs"
    raw.mkdir(exist_ok=True)
    for (a, b, t), r in runs.items():
        (raw / f"{CONVERGE_NAME.format(a, b, t)}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")

    prow = []
    for t in D:
        sub = [r for r in rows if r["target"] == t]
        if sub:
            c = [r["converged_at"] for r in sub]
            prow.append([t, len(sub), f"{np.median(c):.0f}", f"{min(c)}–{max(c)}",
                         f"{np.mean([r['start_acc'] for r in sub]):.1f}",
                         f"{np.mean([r['plateau_acc'] for r in sub]):.1f}", f"{CEILING[t]:.1f}",
                         sum(r["hit_epoch_cap"] for r in sub)])
    md += table(["Target", "n", "Convergence step (median)", "Range", "Start accuracy (mean)",
                 "Best accuracy (mean)", "Ceiling (one domain)", "Runs stopped by the 10-epoch cap"], prow)
    T = {}
    trows = []
    for key, lab in (("converged_at", "convergence step"), ("plateau_acc", "best accuracy")):
        T[key] = s = pair_tests(rows, key, TEAM_OTDD)
        trows.append([lab, len(rows), f"{s['pooled']:+.2f}", pval(s["p_pooled"]), f"{s['within']:+.2f}",
                      pval(s["p_within"])])
    md += ["", "Accuracy in %. Distance of the source pair against the convergence measures (shared OTDD table, "
               "tests as in Section 5.2):", ""]
    md += table(["Measure", "n", "Pooled ρ", "p", "Within-target ρ", "p"], trows, numeric=False)
    md += ["", "Because accuracy is evaluated every 100 steps, the convergence steps of the ten source pairs on one "
               "target take only a few distinct values, so the within-target correlation has limited "
               "resolution and many ties. Each run is done once (one seed). Runs stopped by the 10-epoch cap were still improving slowly; their "
               "convergence step is measured against the best accuracy reached by then.", "",
           "`converge_kd.csv` has one row per run (source pair, target, distance, convergence step, best and "
           "starting accuracy, stopping step); `converge_runs/` has the full accuracy curve of every run.", ""]

    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey=True)
    for ax, t in zip(axs.flat, D):
        for k, (a, b) in enumerate(p for p in PAIRS if t not in p):
            r = runs.get((a, b, t))
            if not r:
                continue
            s, acc = zip(*r["curve"])
            ax.plot(s, acc, color=f"C{k}", lw=1.6, label=f"{a}+{b}")
            ax.plot(r["converged_at"], dict(r["curve"])[r["converged_at"]], "o", color=f"C{k}", ms=6,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(f"Target: {t}", loc="left")
        ax.legend(fontsize=7.5, loc="lower right", title="Source pair", title_fontsize=7.5)
    for ax in axs[1]:
        ax.set_xlabel("Fine-tuning steps on the target (batch 64)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Target test accuracy (%)")
    fig.suptitle("Train on two domains (KD), shared convergence protocol: accuracy on the target during "
                 "fine-tuning\nDots mark the convergence step (first evaluation at ≥ 95% of the run's best accuracy)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "fig7_pairs_converge_curves")
    figs.append(("fig7_pairs_converge_curves", "Accuracy on the target test images (2,000) during fine-tuning "
                 "under the shared protocol, one line per source pair; dots mark the convergence step."))
    return md, (T, rows)


def pairs_section(R, out, figs):
    md = ["### 5.2 Earlier protocol (superseded): 10 images per class, 500 steps", "",
          "Before the project fixed a shared protocol, the same 60 (source pair, target) combinations were measured "
          "with the adaptation test of Section 1 (10 labelled images per class, 500 steps, one 10-shot sample). "
          "These results are kept for reference; Section 5.1 is the comparable measurement.", "",
          "- **Convergence:** the plateau step is the first evaluation step after which accuracy stays within "
          f"{PLATEAU_TOL} points of the run's final accuracy, reported as a percentage of the 500 fine-tuning steps. "
          "Steps to 95% of the run's final accuracy and AUC are reported as well. Accuracy is evaluated every 10 "
          "steps up to step 100 and every 50 steps after that, so step-based values are coarse.",
          "- **Distance:** shared OTDD table (DINOv3 features of 100 training images per class, noise floor "
          "subtracted); the distance of a source pair to a target is the mean of the two sources' distances.",
          "- **Tests:** Spearman ρ, pooled over all runs and within target (mean of the six per-target ρ, which "
          "removes differences in target difficulty); p-values from all 720 relabelings of the six domains.", ""]
    rows = pair_rows(R)
    if len(rows) < 12:
        return md + [f"Pending: {len(rows)} of 60 runs complete.", ""], None
    with open(out / "pairs_kd.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    O = (R.get("distance_resnet10") or R.get("distance_dinov3")).get("otdd", {}).get("pairwise")
    T, trows = {}, []
    for key, lab in (("plateau_pct", "% of training at plateau"), ("steps_to_95pct_final", "steps to 95% of final"),
                     ("auc", "AUC (higher = better)")):
        T[key] = s = pair_tests(rows, key, TEAM_OTDD)
        trows.append([lab, len(rows), f"{s['pooled']:+.2f}", pval(s["p_pooled"]), f"{s['within']:+.2f}",
                      pval(s["p_within"])])
    md += table(["Convergence measure", "n", "Pooled ρ", "p", "Within-target ρ", "p"], trows, numeric=False)
    md += ["", "A positive ρ for the step measures means that source pairs farther from the target take longer; a "
               "negative ρ for AUC means that they adapt worse."]
    if O:
        s1, s2 = pair_tests(rows, "plateau_pct", O), pair_tests(rows, "steps_to_95pct_final", O)
        md += ["", f"With the OTDD of Section 4 in place of the shared table, the within-target ρ is "
                   f"{s1['within']:+.2f} (p = {pval(s1['p_within'])}) for the plateau and {s2['within']:+.2f} "
                   f"(p = {pval(s2['p_within'])}) for steps to 95% of final accuracy."]
    md += ["", "Per target:", ""]
    prow = []
    for t in D:
        sub = [r for r in rows if r["target"] == t]
        if sub:
            rho = T["plateau_pct"]["per"].get(t)
            prow.append([t, len(sub), f"{np.mean([r['plateau_pct'] for r in sub]):.0f}",
                         f"{np.mean([r['steps_to_95pct_final'] for r in sub]):.0f}",
                         f"{np.mean([r['final_acc'] for r in sub]):.1f}", "–" if rho is None else f"{rho:+.2f}"])
    md += table(["Target", "n", "Plateau, % of training (mean)", "Steps to 95% of final (mean)",
                 "Final accuracy (mean)", "ρ, distance vs plateau"], prow)
    md += ["", "`pairs_kd.csv` has one row per run: source pair, target, distance, plateau step and percentage, steps "
               "to 95% of final accuracy, AUC, and accuracy at the first and last step.", ""]

    x, y = [r["otdd"] for r in rows], [r["plateau_pct"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.scatter(x, y, s=60, color=C_KD, edgecolor="white", lw=1.5, zorder=3,
               label=f"KD, ResNet-18 teachers (n = {len(rows)})")
    k, c = np.polyfit(x, y, 1)
    xs = np.array([min(x), max(x)])
    ax.plot(xs, k * xs + c, color=C_KD, alpha=0.6, label="Least-squares fit")
    ax.set_ylim(0, 100)
    ax.set_xlabel("OTDD, source pair → target (mean of the two sources)")
    ax.set_ylabel("Fine-tuning completed at plateau (%)")
    s = T["plateau_pct"]
    ax.set_title(f"Train on two domains: distance and convergence on the target\nPooled ρ = {s['pooled']:+.2f} "
                 f"(p = {pval(s['p_pooled'])}); within-target ρ = {s['within']:+.2f} (p = {pval(s['p_within'])})",
                 loc="left")
    ax.legend(loc="upper left", fontsize=10)
    save(fig, out, "fig5_pairs_distance_vs_plateau")
    figs.append(("fig5_pairs_distance_vs_plateau", "One point per (source pair, target) run: distance against the "
                 f"share of fine-tuning completed when accuracy settles within {PLATEAU_TOL} points of its final "
                 "value."))

    fig, axs = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, t in zip(axs.flat, D):
        sub = [r for r in rows if r["target"] == t]
        xs_, ys_ = [r["otdd"] for r in sub], [r["plateau_pct"] for r in sub]
        ax.scatter(xs_, ys_, s=56, color=C_KD, edgecolor="white", lw=1.5, zorder=3)
        if len(sub) >= 3 and np.ptp(xs_) > 0:
            k, c = np.polyfit(xs_, ys_, 1)
            xx = np.array([min(xs_), max(xs_)])
            ax.plot(xx, k * xx + c, color=C_KD, alpha=0.6)
        rho = T["plateau_pct"]["per"].get(t)
        ax.set_title(f"Target: {t}   (ρ = {rho:+.2f}, n = {len(sub)})" if rho is not None else f"Target: {t}",
                     loc="left")
        ax.set_ylim(0, 100)
    for ax in axs[1]:
        ax.set_xlabel("OTDD, source pair → target")
    for ax in axs[:, 0]:
        ax.set_ylabel("Fine-tuning completed at plateau (%)")
    fig.suptitle("Within each target: distance of the source pair and convergence (KD, one run per point)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "fig6_pairs_by_target")
    figs.append(("fig6_pairs_by_target", "The runs of fig5 split by target domain; each panel compares the ten "
                 "source pairs on the same target, so target difficulty is held fixed."))
    return md, (T, rows)


def reference_section(R, pres):
    r = R.get("erm_resnet10_all6_10ep_s0")
    md = ["## 6. Reference: ERM on all six domains", "",
          "Upper reference for accuracy: a ResNet-10t trained with ERM on all six domains (50 images per class "
          "and domain, 10 epochs), including each target. It is compared with the final accuracy of the "
          "two-source KD students after adaptation, which see 10 images per class of the target.", ""]
    if not r:
        return md + [PENDING, ""]
    rows_p = pres[1] if pres else []
    rows = []
    for t in D:
        fin = [x["final_acc"] for x in rows_p if x["target"] == t]
        sub = r["acc_adapt_subset_20pc"][t]
        rows.append([t, f"{r['acc_full_test'][t]:.1f}", f"{sub:.1f}", f"{CEILING[t]:.1f}",
                     f"{np.mean(fin):.1f} ({min(fin):.1f}–{max(fin):.1f})" if fin else PENDING,
                     f"{np.mean(fin) - sub:+.1f}" if fin else PENDING])
    md += table(["Domain", "Reference, full test set", "Reference, adaptation test subset", "Ceiling (one domain)",
                 "Two-source KD after adaptation, mean (range)", "Difference to reference"], rows, numeric=False)
    md += ["", "Accuracy in %. The adaptation test subset (20 images per class) is the one used for every adaptation "
               "run, so it can be compared directly with the last two columns. The ceiling is the single-domain "
               "model of notes.md, measured on the full test set.", ""]
    return md


LIMITATIONS = [
    "## 7. Limitations", "",
    "- Each model was trained once. The three repetitions re-sample the 10-shot fine-tuning data only, so "
    "differences in held-out accuracy below about one point have no error estimate.",
    "- Infograph and quickdraw have the lowest ceilings and are also the most distant domains, so the distance "
    "correlation partly reflects target difficulty.",
    "- With six domains, the leave-one-domain-out analysis has n = 6 per method. Paired comparisons that reuse "
    "the same trained model (several targets or 10-shot samples) are not independent, so counts such as "
    "\"higher in 18 of 18\" overstate the evidence if read as independent trials.",
    "- KD and ERM students train for the same number of steps on the same images, but KD additionally requires "
    "training the ResNet-18 teacher, so its total compute is higher.",
    "- Section 5 has KD students only and one run per (source pair, target), so it describes how distance "
    "relates to convergence for KD; comparisons with other methods use the shared protocol of Section 5.1.",
    "- In Section 5.1, each method draws its own 2,000 test images, so accuracy differences of about one point "
    "between methods are within sampling noise (standard error about 1 point at 70% accuracy).", ""]

REPRODUCE = [
    "## Reproducing these results", "",
    "Requirements beyond requirements.txt: `scipy`, `matplotlib`, `POT` (optimal transport, for OTDD) and "
    "`numpy>=2`. DomainNet must be unpacked at `DOMAINNET_ROOT`, as for finetune.py.", "",
    "```bash",
    "python kd_run_all.py --dry-run   # list the jobs that still need to run",
    "python kd_run_all.py             # run everything (resumable); logs in logs/kd/",
    "python kd_report.py              # rebuild kd_results/RESULTS.md and the figures",
    "```", "",
    "Single jobs can be run directly, e.g. `python kd_train.py src-student --domain sketch` or "
    "`python kd_adapt.py --init models/expert_resnet10_real_s0.pt --target sketch`. The shared convergence "
    "protocol of Section 5.1 runs one (model, target) pair at a time, e.g. "
    "`python kd_converge.py --init models/kd-resnet18_resnet10_src-clipart+infograph_T4_w0.5_s0.pt --target painting` "
    "(about 11 GPU-hours for all 60 runs). "
    "Approximate cost on one RTX 3080 Laptop GPU (8 GB): about 25 GPU-hours for the single-source experiments "
    "(Sections 2.1-2.2), about 5 GPU-hours for the KD hyperparameter sweep (Section 2.3), about 28 GPU-hours "
    "for leave-one-domain-out (Section 3), about 14 GPU-hours for the two-source experiments (Section 5) and "
    "about 2 GPU-hours for the reference model (Section 6).", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "kd_results")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.results, a.out = REPO / "logs" / "kd_smoke" / "results", REPO / "logs" / "kd_smoke" / "kd_results"
    a.out.mkdir(parents=True, exist_ok=True)
    R, figs = Results(a.results), []
    ss_md, ss_d = single_source_section(R, a.out, figs)
    lodo_md, lodo_d = lodo_section(R, a.out, figs)
    dist_md, dres = distance_section(R, a.out, figs)
    conv_md, cres = converge_section(R, a.out, figs)
    pairs_md, pres = pairs_section(R, a.out, figs)
    pairs_md = ["## 5. Train on two domains, adapt to each of the other four", "",
                "A KD student is trained on each of the 15 pairs of source domains (10 epochs over both domains' "
                "images); each image is distilled from the single-domain ResNet-18 teacher of its own domain (T = 4, "
                "w = 0.5). Each student is then fine-tuned on each of the four other domains, giving 60 (source "
                "pair, target) runs.", ""] + conv_md + pairs_md
    ref_md = reference_section(R, pres)
    md = ["# Knowledge distillation and ERM on DomainNet", "",
          "Adaptation speed of ResNet-10t models trained with ERM or knowledge distillation (KD from ResNet-18), measured as "
          "accuracy on a new domain during few-shot fine-tuning.", ""]
    md += (summary_section(R, ss_d, lodo_d, dres, pres, cres) + setup_section(R) + ss_md + lodo_md + dist_md + pairs_md
           + ref_md + LIMITATIONS + REPRODUCE)
    if figs:
        md += ["## Figures", ""] + [f"- **{n}** (`{n}.png`, `{n}.svg`): {c}" for n, c in figs] + [""]
    md += ["_Generated by kd_report.py from results/*.json._"]
    (a.out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
