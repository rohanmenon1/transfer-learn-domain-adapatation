# ResNet-18 ablation: ImageNet-pretrained student, two source domains

## Setup

- **Phase 1** (`kd_r18_train.py`): torchvision ResNet-18 (ImageNet weights) with a new 345-way head, distilled from the DINOv3 ViT-B source teacher of each image's domain (KD, T = 4, weight 0.5) on two source domains; the shared manifest's 50 images per class per domain; AdamW (backbone 1e-4, head 1e-3, weight decay 0.05), batch 64, 100-step warm-up then constant learning rate, 20 epochs. 15 source pairs.
- **Phase 2** (`kd_r18_converge.py`): the shared convergence protocol of `kd_converge.py` on each of the four held-out targets (60 runs). **No transfer**: the same ImageNet ResNet-18 and head trained directly on the target (6 runs).
- **Speedup** = no-transfer convergence step ÷ KD convergence step (> 1: KD converges sooner).
- **Distance**: the OTDD of a source pair to a target is the mean of the two sources' single-domain OTDD. Three versions: the shared DINOv3 table (100 images/class, noise floor subtracted), and `pair_distances.py` (fine-tuning-results branch) on DINOv3 and on ImageNet ResNet-18 features of the manifest's 50 images/class (no noise floor). The last two are processed identically.
- **Statistics**: Spearman ρ. Within target = mean of the six per-target ρ (10 runs each); pooled = all 60 runs. p-values from all 720 relabelings of the six domains, because runs that share a domain are not independent. One seed.

## 1. KD vs no transfer

Median and range over the 10 source pairs that leave each target out.

| Target | No-transfer convergence step | KD median step | Speedup, median (range) | No-transfer best accuracy (%) | KD median best accuracy (%) | KD runs at the 10-epoch cap |
|---|---|---|---|---|---|---|
| clipart | 1200 | 700 | 1.71× (1.09–2.40) | 63.1 | 62.8 | 2/10 |
| infograph | 900 | 900 | 1.00× (0.75–1.29) | 27.3 | 29.9 | 0/10 |
| painting | 800 | 800 | 1.02× (0.61–1.60) | 52.9 | 52.6 | 1/10 |
| quickdraw | 1800 | 1700 | 1.06× (0.95–1.39) | 54.8 | 54.2 | 7/10 |
| real | 600 | 750 | 0.80× (0.50–1.50) | 70.3 | 67.0 | 2/10 |
| sketch | 1100 | 1100 | 1.00× (0.92–1.10) | 49.9 | 51.5 | 2/10 |

## 2. Distance and adaptation

Spearman ρ between the source pair's distance to the target and each run's outcome. Within a target the no-transfer step is a constant, so the within-target ρ of the speedup is that of the convergence step with the opposite sign.

| Distance | Outcome | Within-target ρ | p | Pooled ρ | p |
|---|---|---|---|---|---|
| Shared table (DINOv3) | convergence step | +0.50 | 0.004 | +0.59 | 0.054 |
| Shared table (DINOv3) | best accuracy | -0.82 | 0.004 | -0.27 | 0.522 |
| Shared table (DINOv3) | speedup | -0.50 | 0.004 | -0.37 | 0.158 |
| pair_distances.py, DINOv3 | convergence step | +0.53 | 0.004 | +0.55 | 0.078 |
| pair_distances.py, DINOv3 | best accuracy | -0.80 | 0.006 | -0.28 | 0.499 |
| pair_distances.py, DINOv3 | speedup | -0.53 | 0.004 | -0.39 | 0.126 |
| pair_distances.py, ResNet-18 | convergence step | +0.55 | 0.001 | +0.67 | 0.031 |
| pair_distances.py, ResNet-18 | best accuracy | -0.75 | 0.004 | -0.25 | 0.543 |
| pair_distances.py, ResNet-18 | speedup | -0.55 | 0.001 | -0.34 | 0.168 |

Per-target ρ, convergence step vs distance: Shared table (DINOv3): clipart +0.28, infograph -0.01, painting +0.85, quickdraw +0.58, real +0.85, sketch +0.48; pair_distances.py, ResNet-18: clipart +0.39, infograph +0.20, painting +0.85, quickdraw +0.56, real +0.81, sketch +0.48.

![Distance vs convergence](fig_r18_distance_vs_convergence.png)

*Convergence step (top) and best target accuracy (bottom) against the distance of the source pair to the target, with the shared DINOv3 table (left) and ResNet-18 features (right).*

## 3. Agreement of the distances

Spearman ρ between two distance tables, over the 30 ordered single-domain cells and over the 60 (source pair → target) runs.

| Comparison | ρ, 30 cells | p | ρ, 60 runs | p |
|---|---|---|---|---|
| pair_distances.py, DINOv3 vs pair_distances.py, ResNet-18 | +0.94 | 0.001 | +0.93 | 0.001 |
| Shared table (DINOv3) vs pair_distances.py, ResNet-18 | +0.95 | 0.003 | +0.96 | 0.001 |
| Shared table (DINOv3) vs pair_distances.py, DINOv3 | +0.98 | 0.001 | +0.99 | 0.001 |

The shared table differs from the `pair_distances.py` DINOv3 values by a near-constant offset (mean -3.39, SD 0.24 per cell), so the noise-floor subtraction and the 100 vs 50 images per class change the values but hardly their order. For ResNet-18, the mean of the two single-source distances and the pooled (joint) OTDD of `pair_distances.py` agree with ρ = +0.99 over the 60 runs.

## 4. Do ResNet-18 and DINOv3 favour the same source pairs?

Per target, Spearman ρ between the ResNet-18 and DINOv3 ViT-S KD runs (shared protocol, shared manifest; n = 60 matched runs) over the 10 source pairs. p from shuffling the source pairs within each target (20,000 shuffles) for the mean of the six per-target ρ.

| Outcome | clipart | infograph | painting | quickdraw | real | sketch | Mean ρ | p |
|---|---|---|---|---|---|---|---|---|
| convergence step | +0.23 | +0.09 | +0.66 | +0.69 | +0.79 | +0.36 | +0.47 | < 0.001 |
| best accuracy | +0.66 | +0.67 | +0.78 | +0.27 | +0.31 | +0.54 | +0.54 | < 0.001 |

## Caveats

- One seed; one no-transfer run per target.
- Accuracy is evaluated every 100 steps, so convergence steps within a target take few distinct values.
- KD runs that stop at the 10-epoch cap (mostly quickdraw) have an underestimated convergence step.
- Six domains: the correlations describe trends across a small set of domains.

## Single-domain OTDD, ResNet-18 features (row = source, column = target)

| Source \ target | clipart | infograph | painting | quickdraw | real | sketch |
|---|---|---|---|---|---|---|
| clipart | – | 21.81 | 21.69 | 28.45 | 21.86 | 19.77 |
| infograph | 21.90 | – | 23.26 | 31.16 | 23.59 | 22.38 |
| painting | 21.64 | 23.15 | – | 30.97 | 19.58 | 21.55 |
| quickdraw | 28.37 | 30.97 | 30.87 | – | 30.36 | 25.50 |
| real | 22.04 | 23.50 | 19.72 | 30.64 | – | 22.04 |
| sketch | 19.66 | 22.35 | 21.46 | 25.70 | 22.04 | – |

## Files

- `fig_r18_distance_vs_convergence.png/.svg`: the figure in Section 2.
- `r18_converge.csv`: one row per KD run (source pair, target, convergence step, best and starting accuracy, stopping step, 10-epoch-cap flag, no-transfer step, speedup, the three distances and the joint ResNet-18 OTDD).
- `pair_distances_r18.csv`: output of `pair_distances.py` on ResNet-18 features.
- `converge_runs/`: the full accuracy curve of every run (60 KD, 6 no transfer).
