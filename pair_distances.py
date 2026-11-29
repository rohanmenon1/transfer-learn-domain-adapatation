#!/usr/bin/env python3
"""
pair_distances.py

High-performance Optimal Transport Dataset Distance (OTDD) for all 60 (pair -> target) pairs:
- Uses pre-extracted and cached DINOv3 features.
- Parallel multithreaded Bures-Wasserstein calculation across 12 CPU cores.
- Exploits symmetry: computes only 15 unique domain pairs instead of 36.
- Zero-cost multi-source label transport: samples inherit their source domain's class distribution.
- Fast exact EMD solves via POT.
- Exports complete results to CSV and JSON.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ot
import torch
from torch.utils.data import DataLoader

from common import DOMAINS, NUM_CLASSES, NUM_WORKERS, DomainNet, backbone


def parse_args():
    p = argparse.ArgumentParser(description="Compute OTDD distances for all 60 (source pair -> target) pairs")
    p.add_argument("--backbone", default="dinov3", choices=["dinov3", "resnet", "dino", "deit"], help="Feature backbone")
    p.add_argument("--dim", type=int, default=64, help="PCA projection dimension (default: 64)")
    p.add_argument("--samples", type=int, default=1500, help="Number of samples per domain for OT solver (default: 1500)")
    p.add_argument("--per-class", type=int, default=50, help="Samples per class for feature extraction (default: 50)")
    p.add_argument("--cache-features", type=Path, default=None, help="Path to cache extracted features")
    p.add_argument("--output-csv", type=Path, default=Path("results/pair_distances.csv"), help="Output CSV path")
    p.add_argument("--output-json", type=Path, default=Path("results/pair_distances.json"), help="Output JSON path")
    return p.parse_args()


def sqrtm(S: torch.Tensor) -> torch.Tensor:
    """Matrix square root via eigen-decomposition."""
    w, Q = torch.linalg.eigh(S)
    return Q @ torch.diag_embed(w.clamp(min=1e-8).sqrt()) @ Q.transpose(-1, -2)


def compute_gaussians(X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-class mean and covariance matrices."""
    dim = X.shape[1]
    means = torch.zeros(NUM_CLASSES, dim, dtype=torch.float64)
    covs = torch.zeros(NUM_CLASSES, dim, dim, dtype=torch.float64)
    reg = 1e-4 * torch.eye(dim, dtype=torch.float64)

    for c in range(NUM_CLASSES):
        mask = (y == c)
        count = mask.sum()
        if count > 1:
            Xc = X[mask]
            means[c] = Xc.mean(0)
            covs[c] = torch.cov(Xc.T, correction=0) + reg
        elif count == 1:
            means[c] = X[mask].squeeze(0)
            covs[c] = 1e-3 * torch.eye(dim, dtype=torch.float64)
        else:
            covs[c] = 1e-3 * torch.eye(dim, dtype=torch.float64)
    return means, covs


def compute_label_distance_matrix_fast(stats_a: Tuple[torch.Tensor, torch.Tensor], stats_b: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """
    Multithreaded pairwise Bures-Wasserstein distances between class Gaussians.
    W_2(N(m1, S1), N(m2, S2))^2 = ||m1 - m2||^2 + Tr(S1 + S2 - 2*(S1^1/2 S2 S1^1/2)^1/2)
    """
    (mu1, cov1), (mu2, cov2) = stats_a, stats_b
    root1 = sqrtm(cov1)
    trace2 = cov2.diagonal(dim1=-2, dim2=-1).sum(-1)

    def calc_row(i: int):
        inner = sqrtm(root1[i] @ cov2 @ root1[i])
        return cov1[i].trace() + trace2 - 2.0 * inner.diagonal(dim1=-2, dim2=-1).sum(-1)

    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=12) as executor:
        W_rows = list(executor.map(calc_row, range(NUM_CLASSES)))

    W = torch.stack(W_rows)
    dist_means = torch.cdist(mu1, mu2) ** 2
    return dist_means + W.clamp(min=0)


def compute_otdd_distance(
    Xa: torch.Tensor,
    ya: torch.Tensor,
    Xb: torch.Tensor,
    yb: torch.Tensor,
    D_label: torch.Tensor,
    samples: int = 1500,
    seed: int = 0,
) -> float:
    """Computes Earth Mover's Distance between two sample distributions."""
    g = torch.Generator().manual_seed(seed)
    n_a = min(len(ya), samples)
    n_b = min(len(yb), samples)

    ia = torch.randperm(len(ya), generator=g)[:n_a]
    ib = torch.randperm(len(yb), generator=g)[:n_b]

    feat_cost = torch.cdist(Xa[ia], Xb[ib]) ** 2
    label_cost = D_label[ya[ia]][:, yb[ib]]
    cost = (feat_cost + label_cost).numpy()

    w_a = ot.unif(n_a)
    w_b = ot.unif(n_b)

    val = ot.emd2(w_a, w_b, cost, numItermax=5_000_000)
    return float(val ** 0.5)


def main():
    start_time = time.time()
    args = parse_args()
    Path("results").mkdir(exist_ok=True)

    cache_path = args.cache_features or Path(f"results/features_{args.backbone}_pc{args.per_class}.pt")

    # 1. Load cached features
    print(f"Loading cached features from: {cache_path}...", flush=True)
    raw_data = torch.load(cache_path, weights_only=False)

    # 2. Global PCA projection
    print(f"Fitting global PCA to {args.dim} dimensions...", flush=True)
    all_X = torch.cat([X for X, _ in raw_data.values()])
    mean = all_X.mean(0)
    _, _, V = torch.pca_lowrank(all_X - mean, q=args.dim, center=False)

    pca_data: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    domain_gaussians: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for d, (X, y) in raw_data.items():
        X_proj = (X - mean) @ V
        pca_data[d] = (X_proj, y)
        domain_gaussians[d] = compute_gaussians(X_proj, y)

    # 3. Compute single-domain pairwise OTDD distances using symmetry
    print("\nComputing single-domain pairwise OTDD distances (multithreaded across 12 cores)...", flush=True)
    single_dist: Dict[Tuple[str, str], float] = {}
    label_dist_matrices: Dict[Tuple[str, str], torch.Tensor] = {}

    single_pairs = list(itertools.combinations(DOMAINS, 2))  # 15 pairs
    for a, b in single_pairs:
        t_pair = time.time()
        D_label_ab = compute_label_distance_matrix_fast(domain_gaussians[a], domain_gaussians[b])
        D_label_ba = D_label_ab.T  # Exploits exact symmetry: W2(N_a, N_b) = W2(N_b, N_a)

        label_dist_matrices[(a, b)] = D_label_ab
        label_dist_matrices[(b, a)] = D_label_ba

        Xa, ya = pca_data[a]
        Xb, yb = pca_data[b]

        d_ab = compute_otdd_distance(Xa, ya, Xb, yb, D_label_ab, samples=args.samples, seed=0)
        d_ba = compute_otdd_distance(Xb, yb, Xa, ya, D_label_ba, samples=args.samples, seed=0)

        single_dist[(a, b)] = d_ab
        single_dist[(b, a)] = d_ba
        print(f"  {a:<10} <-> {b:<10} | {a}->{b}: {d_ab:.3f} | {b}->{a}: {d_ba:.3f} ({time.time() - t_pair:.1f}s)", flush=True)

    for d in DOMAINS:
        single_dist[(d, d)] = 0.0

    # 4. Compute all 60 (source_1 + source_2 -> target) pair distances
    print("\n" + "=" * 70)
    print("Computing OTDD for all 60 (pair -> target) adaptation pairs...")
    print("=" * 70, flush=True)

    source_pairs = list(itertools.combinations(DOMAINS, 2))  # 15 pairs
    results = []

    for s1, s2 in source_pairs:
        pair_label = f"{s1}+{s2}"
        X_s1, y_s1 = pca_data[s1]
        X_s2, y_s2 = pca_data[s2]

        remaining_targets = [d for d in DOMAINS if d not in (s1, s2)]  # 4 targets per pair

        for tgt in remaining_targets:
            d_s1 = single_dist[(s1, tgt)]
            d_s2 = single_dist[(s2, tgt)]
            d_mean = (d_s1 + d_s2) / 2.0
            d_min = min(d_s1, d_s2)
            d_max = max(d_s1, d_s2)
            d_harmonic = 2.0 * (d_s1 * d_s2) / (d_s1 + d_s2) if (d_s1 + d_s2) > 0 else 0.0

            # For pooled joint OTDD: Sample uniformly from s1 and s2
            X_tgt, y_tgt = pca_data[tgt]
            half_samples = args.samples // 2

            g = torch.Generator().manual_seed(0)
            ia1 = torch.randperm(len(y_s1), generator=g)[:min(len(y_s1), half_samples)]
            ia2 = torch.randperm(len(y_s2), generator=g)[:min(len(y_s2), half_samples)]
            itgt = torch.randperm(len(y_tgt), generator=g)[:min(len(y_tgt), args.samples)]

            # Combined source samples
            X_joint_sample = torch.cat([X_s1[ia1], X_s2[ia2]])
            
            # Ground cost: compute feature cost
            feat_cost = torch.cdist(X_joint_sample, X_tgt[itgt]) ** 2

            # Label cost uses s1's class gaussians for s1 samples, and s2's for s2 samples
            D_label_s1_tgt = label_dist_matrices[(s1, tgt)]
            D_label_s2_tgt = label_dist_matrices[(s2, tgt)]

            label_cost_s1 = D_label_s1_tgt[y_s1[ia1]][:, y_tgt[itgt]]
            label_cost_s2 = D_label_s2_tgt[y_s2[ia2]][:, y_tgt[itgt]]
            label_cost_joint = torch.cat([label_cost_s1, label_cost_s2], dim=0)

            cost = (feat_cost + label_cost_joint).numpy()
            n_joint = len(X_joint_sample)
            n_tgt = len(itgt)
            d_joint = float(ot.emd2(ot.unif(n_joint), ot.unif(n_tgt), cost, numItermax=5_000_000) ** 0.5)

            row = {
                "source_1": s1,
                "source_2": s2,
                "pair_label": pair_label,
                "target": tgt,
                "joint_otdd": round(d_joint, 3),
                "s1_otdd": round(d_s1, 3),
                "s2_otdd": round(d_s2, 3),
                "mean_otdd": round(d_mean, 3),
                "min_otdd": round(d_min, 3),
                "max_otdd": round(d_max, 3),
                "harmonic_otdd": round(d_harmonic, 3),
            }
            results.append(row)
            print(f"[{pair_label:<24} -> {tgt:<10}] Joint: {d_joint:.3f} | S1: {d_s1:.3f} | S2: {d_s2:.3f} | Mean: {d_mean:.3f}", flush=True)

    # 5. Export to CSV and JSON
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved 60-pair distance CSV to: {args.output_csv}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved 60-pair distance JSON to: {args.output_json}")

    # 6. Print Top-5 Closest and Top-5 Furthest Pairs
    results_sorted = sorted(results, key=lambda x: x["joint_otdd"])
    print("\n" + "=" * 65)
    print("TOP 5 CLOSEST (PAIR -> TARGET) PAIRS (Easiest Transfer):")
    print("=" * 65)
    for r in results_sorted[:5]:
        print(f"  {r['pair_label']:<24} -> {r['target']:<10} | Joint OTDD: {r['joint_otdd']:.3f} (Mean: {r['mean_otdd']:.3f})")

    print("\n" + "=" * 65)
    print("TOP 5 FURTHEST (PAIR -> TARGET) PAIRS (Hardest Transfer):")
    print("=" * 65)
    for r in results_sorted[-5:]:
        print(f"  {r['pair_label']:<24} -> {r['target']:<10} | Joint OTDD: {r['joint_otdd']:.3f} (Mean: {r['mean_otdd']:.3f})")

    print(f"\nTotal Elapsed Time: {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
