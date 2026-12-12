# Knowledge distillation and ERM on DomainNet

Adaptation speed of ResNet-10t models trained with ERM or knowledge distillation (KD from ResNet-18), measured as accuracy on a new domain during few-shot fine-tuning.

## Summary

- **Single-source transfer:** KD with a ResNet-18 teacher differs from ERM in adaptation AUC by +1.46 points on average (higher in 10 of 15 comparisons; experiment still running).
- **Leave-one-domain-out:** KD with a ResNet-18 teacher differs from ERM in adaptation AUC by +0.00 points (higher in 0 of 3 comparisons, from 6 models × 3 samples); KD with source-expert teachers by +0.00.
- **Training on DomainNet sources:** ERM adapts -12.5 AUC points better on average than pretrained ResNet-10 without DomainNet training, except on sketch, where the pretrained model adapts better.

## 1. Experimental setup

| Item | Setting |
|---|---|
| Student | ResNet-10t (`resnet10t`, 5.44M parameters, ImageNet-1k pretrained `c3_in1k`) |
| Teacher | ResNet-18 (`resnet18.a1_in1k`, 11.69M parameters, ImageNet-1k pretrained `a1_in1k`), fine-tuned on the same source data with the same recipe, then frozen |
| Training data | 50 images per class and domain (seeded sample, identical to finetune.py), 345 classes |
| Training recipe | finetune.py: AdamW (backbone lr 3e-5, head lr 1e-3, weight decay 0.05), batch 64, 1-epoch warm-up then cosine decay, bf16 |
| Training length | one or two source domains: 10 epochs over the source images (finetune.py); five source domains: 5,000 steps (DomainBed default); all six domains (reference): 10 epochs |
| ERM | cross-entropy on the source data |
| KD | Hinton et al. (2015): (1 − w) cross-entropy + w KL divergence to the teacher at temperature T. Sections 2.1-2.2 and 3: T = 1, w = 0.5; Section 5: T = 4, w = 0.5, chosen by the sweep in Section 2.3 |
| Baseline | pretrained ResNet-10t without DomainNet training. Its classifier head is first fitted on the 10-shot data with the backbone frozen, then the whole model is fine-tuned (LP-FT, Kumar et al. 2022); a randomly initialised head would put it at an unfair disadvantage. ERM and KD models keep their trained head. |
| Adaptation test | fine-tune on 10 labelled images per class of the target domain for 500 steps; accuracy on a fixed class-balanced subset of the target test set (20 images per class) |
| Adaptation metrics | steps to reach 80%, 90% and 95% of the target's in-domain ceiling; AUC = mean accuracy over the 500 steps |
| Ceiling | in-domain accuracy of DINOv3 ViT-S fine-tuned on the target domain (notes.md) |
| Shared convergence protocol | Section 5.1 only: fine-tune on 50 images per class of the target until accuracy plateaus, as defined by the project's shared protocol (see Section 5.1) |
| Repetitions | each model is trained once; adaptation tests in Sections 2.2 and 3 are repeated with 3 different 10-shot samples, those in Sections 2.3 and 5.2 use one sample, and each Section 5.1 run is done once |

As a pipeline check, the single-domain ERM model for sketch reaches 1.0% on the sketch test set.

## 2. Single-source transfer (train on one domain, adapt to the other five)

Each model is trained on one source domain and then adapted to each of the five other domains. The ERM model is the single-domain model trained with finetune.py's recipe; the KD model is trained on the same images for the same number of steps, with a ResNet-18 teacher trained on that domain.

### 2.1 Accuracy before adaptation

Top-1 accuracy (%) on the source domain's full test set, and the mean over the other five domains (2,000 test images each), before any target data is used.

| Source | ERM, source | ERM, other five | KD, source | KD, other five | ResNet-18 teacher, source | ResNet-18 teacher, other five |
|---|--:|--:|--:|--:|--:|--:|
| clipart | 2.0 | 0.2 | pending | pending | pending | pending |
| infograph | 0.0 | 0.5 | pending | pending | pending | pending |
| painting | 0.0 | 0.5 | pending | pending | pending | pending |
| quickdraw | 0.0 | 0.2 | pending | pending | pending | pending |
| real | 0.5 | 0.2 | pending | pending | pending | pending |
| sketch | 1.0 | 0.3 | 0.5 | 0.3 | 0.0 | 0.6 |

### 2.2 Adaptation to each target

Mean AUC over the five targets and three 10-shot samples, and the paired difference KD − ERM (same 10-shot samples for both models).

| Source | ERM, mean AUC | KD, mean AUC | KD − ERM, AUC points |
|---|--:|--:|--:|
| clipart | pending | pending | pending |
| infograph | pending | pending | pending |
| painting | pending | pending | pending |
| quickdraw | pending | pending | pending |
| real | pending | pending | pending |
| sketch | 0.4 | 1.8 | +1.46 (range +0.00 to +5.07; higher in 10 of 15) |

**All pairs:** KD − ERM = +1.46 (range +0.00 to +5.07; higher in 10 of 15) over 15 of 90 (source, target, sample) comparisons. Comparisons that share a model are not independent.

### 2.3 KD hyperparameters

Temperature T and KD weight w (cross-entropy weight 1 − w) for single-domain students trained on clipart and sketch and adapted to the other five domains. Each cell is the mean paired AUC difference against the ERM model of the same source over the five targets, using the first 10-shot sample only.

| Setting | KD − ERM AUC, source clipart | KD − ERM AUC, source sketch |
|---|---|---|
| T = 1, w = 0.5 (setting of Section 2.2) | pending | +1.33 (higher in 4 of 5) |
| T = 2, w = 0.5 | pending | +0.47 (higher in 2 of 5) |
| T = 4, w = 0.5 | pending | +1.64 (higher in 5 of 5) |
| T = 2, w = 0.9 | pending | +1.33 (higher in 3 of 5) |
| T = 4, w = 0.9 | pending | +0.16 (higher in 2 of 5) |

## 3. Leave-one-domain-out (train on five domains, adapt to the sixth)

Each model is trained on five domains; the sixth is held out. Two KD teachers are compared: the single-domain models of the five sources (each image taught by the experts of the other sources, as in DAEL, Zhou et al. 2021) and a ResNet-18 trained on the same five domains.

### 3.1 Held-out accuracy

Top-1 accuracy (%) on the held-out domain's full test set, before adaptation.

| Held-out domain | ERM | KD, source-expert teachers | KD, ResNet-18 teacher | ResNet-18 teacher | Ceiling |
|---|--:|--:|--:|--:|--:|
| clipart | pending | pending | pending | pending | 77.2 |
| infograph | pending | pending | pending | pending | 43.1 |
| painting | pending | pending | pending | pending | 71.7 |
| quickdraw | pending | pending | pending | pending | 63.3 |
| real | pending | pending | pending | pending | 80.3 |
| sketch | 0.0 | 0.5 | 0.0 | 0.0 | 67.5 |

### 3.2 Adaptation to the held-out domain

Each cell: accuracy at step 0 / median steps to reach 80, 90 and 95% of the ceiling (– = not reached within 500 steps) / AUC ± standard deviation over three 10-shot samples.

| Held-out domain | ResNet-10, no DomainNet training (LP-FT) | ERM | KD, source-expert teachers | KD, ResNet-18 teacher |
|---|--:|--:|--:|--:|
| clipart | pending | pending | pending | pending |
| infograph | pending | pending | pending | pending |
| painting | pending | pending | pending | pending |
| quickdraw | pending | pending | pending | pending |
| real | pending | pending | pending | pending |
| sketch | 11.2 / –, –, – / 12.5 ± 3.5 | 0.0 / –, –, – / 0.0 ± 0.0 | 0.0 / –, –, – / 0.0 ± 0.0 | 0.0 / –, –, – / 0.0 ± 0.0 |

Paired AUC difference against ERM (same 10-shot samples), over 6 held-out domains × 3 samples. The 18 comparisons come from 6 trained models per method, so they are not independent.

- ResNet-10, no DomainNet training (LP-FT) − ERM: +12.50 (range +8.59 to +15.23; higher in 3 of 3)
- KD, source-expert teachers − ERM: +0.00 (range +0.00 to +0.00; higher in 0 of 3)
- KD, ResNet-18 teacher − ERM: +0.00 (range +0.00 to +0.00; higher in 0 of 3)

## 4. Domain distance and adaptation

Distances are computed on frozen, pretrained ResNet-10 features of 20 training images per class: the Fréchet distance between Gaussian fits of the two feature distributions, and OTDD (Alvarez-Melis & Fusi 2020) with a Gaussian approximation of the label-to-label cost.

Pooled five source domains → held-out domain:

| Held-out domain | OTDD | Fréchet |
|---|--:|--:|
| clipart | 18.7 | 54 |
| infograph | 20.1 | 97 |
| painting | 20.0 | 76 |
| quickdraw | 26.0 | 280 |
| real | 20.0 | 64 |
| sketch | 18.4 | 56 |

Spearman correlation between distance and adaptation AUC (a negative ρ means that more distant targets adapt worse). For single-source pairs, p-values come from an exact Mantel test over all 720 relabelings of the six domains; for the six held-out domains, from a permutation test.

| Comparison | Distance | n | Spearman ρ | p |
|---|---|---|---|---|

## 5. Train on two domains, adapt to each of the other four

A KD student is trained on each of the 15 pairs of source domains (10 epochs over both domains' images); each image is distilled from the single-domain ResNet-18 teacher of its own domain (T = 4, w = 0.5). Each student is then fine-tuned on each of the four other domains, giving 60 (source pair, target) runs.

### 5.1 Shared convergence protocol

Each student is adapted to each of the four other domains with the protocol shared by all methods of the project (`converge.py`; implemented for these models as `kd_converge.py --manifest`, which reads the image lists of the project's shared manifest, `results/dinov3/shared_manifest.json` on the weight-averaging branch, so every method is trained and tested on identical images):

- **Target training data:** 50 images per class of the target training split (seeded sample, seed 0), as listed in the shared manifest.
- **Test data:** 2,000 images drawn at random from the target test split (seed 0), as listed in the shared manifest; the same for every run and every method on that target.
- **Fine-tuning:** AdamW (backbone lr 3e-5, head lr 1e-3, weight decay 0.05), batch 64, 224 px, linear warm-up over 100 steps, then a constant learning rate.
- **Stopping:** accuracy is evaluated every 100 steps; training stops when the best accuracy of the last two epochs is less than 0.5 points above the best accuracy before them, or after 10 epochs.
- **Convergence step:** the first evaluated step whose accuracy reaches 95% of the run's best accuracy (plateau).
- **Source models (before adaptation):** the KD students of Section 5.2, trained on 50 images per class of each source domain with the same sampling rule, drawn from the official image lists; this draw differs from the shared manifest's source images.

Pending: 0 of 60 runs complete.

### 5.2 Earlier protocol (superseded): 10 images per class, 500 steps

Before the project fixed a shared protocol, the same 60 (source pair, target) combinations were measured with the adaptation test of Section 1 (10 labelled images per class, 500 steps, one 10-shot sample). These results are kept for reference; Section 5.1 is the comparable measurement.

- **Convergence:** the plateau step is the first evaluation step after which accuracy stays within 1.5 points of the run's final accuracy, reported as a percentage of the 500 fine-tuning steps. Steps to 95% of the run's final accuracy and AUC are reported as well. Accuracy is evaluated every 10 steps up to step 100 and every 50 steps after that, so step-based values are coarse.
- **Distance:** shared OTDD table (DINOv3 features of 100 training images per class, noise floor subtracted); the distance of a source pair to a target is the mean of the two sources' distances.
- **Tests:** Spearman ρ, pooled over all runs and within target (mean of the six per-target ρ, which removes differences in target difficulty); p-values from all 720 relabelings of the six domains.

Pending: 0 of 60 runs complete.

## 6. Reference: ERM on all six domains

Upper reference for accuracy: a ResNet-10t trained with ERM on all six domains (50 images per class and domain, 10 epochs), including each target. It is compared with the final accuracy of the two-source KD students after adaptation, which see 10 images per class of the target.

| Domain | Reference, full test set | Reference, adaptation test subset | Ceiling (one domain) | Two-source KD after adaptation, mean (range) | Difference to reference |
|---|---|---|---|---|---|
| clipart | 0.0 | 0.8 | 77.2 | pending | pending |
| infograph | 0.5 | 0.0 | 43.1 | pending | pending |
| painting | 0.5 | 0.8 | 71.7 | pending | pending |
| quickdraw | 1.0 | 0.8 | 63.3 | pending | pending |
| real | 0.0 | 0.8 | 80.3 | pending | pending |
| sketch | 0.0 | 0.0 | 67.5 | pending | pending |

Accuracy in %. The adaptation test subset (20 images per class) is the one used for every adaptation run, so it can be compared directly with the last two columns. The ceiling is the single-domain model of notes.md, measured on the full test set.

## 7. Limitations

- Each model was trained once. The three repetitions re-sample the 10-shot fine-tuning data only, so differences in held-out accuracy below about one point have no error estimate.
- Infograph and quickdraw have the lowest ceilings and are also the most distant domains, so the distance correlation partly reflects target difficulty.
- With six domains, the leave-one-domain-out analysis has n = 6 per method. Paired comparisons that reuse the same trained model (several targets or 10-shot samples) are not independent, so counts such as "higher in 18 of 18" overstate the evidence if read as independent trials.
- KD and ERM students train for the same number of steps on the same images, but KD additionally requires training the ResNet-18 teacher, so its total compute is higher.
- Section 5 has KD students only and one run per (source pair, target), so it describes how distance relates to convergence for KD; comparisons with other methods use the shared protocol of Section 5.1.
- In Section 5.1, each method draws its own 2,000 test images, so accuracy differences of about one point between methods are within sampling noise (standard error about 1 point at 70% accuracy).

## Reproducing these results

Requirements beyond requirements.txt: `scipy`, `matplotlib`, `POT` (optimal transport, for OTDD) and `numpy>=2`. DomainNet must be unpacked at `DOMAINNET_ROOT`, as for finetune.py.

```bash
python kd_run_all.py --dry-run   # list the jobs that still need to run
python kd_run_all.py             # run everything (resumable); logs in logs/kd/
python kd_report.py              # rebuild kd_results/RESULTS.md and the figures
```

Single jobs can be run directly, e.g. `python kd_train.py src-student --domain sketch` or `python kd_adapt.py --init models/expert_resnet10_real_s0.pt --target sketch`. The shared convergence protocol of Section 5.1 runs one (model, target) pair at a time, e.g. `python kd_converge.py --init models/kd-resnet18_resnet10_src-clipart+infograph_T4_w0.5_s0.pt --target painting` (about 11 GPU-hours for all 60 runs). Approximate cost on one RTX 3080 Laptop GPU (8 GB): about 25 GPU-hours for the single-source experiments (Sections 2.1-2.2), about 5 GPU-hours for the KD hyperparameter sweep (Section 2.3), about 28 GPU-hours for leave-one-domain-out (Section 3), about 14 GPU-hours for the two-source experiments (Section 5) and about 2 GPU-hours for the reference model (Section 6).

## Figures

- **fig1_single_source_kd_vs_erm** (`fig1_single_source_kd_vs_erm.png`, `fig1_single_source_kd_vs_erm.svg`): Paired difference in adaptation AUC between the KD and ERM models for every (source, target) pair, averaged over three 10-shot samples.
- **fig2_lodo_heldout_accuracy** (`fig2_lodo_heldout_accuracy.png`, `fig2_lodo_heldout_accuracy.svg`): Accuracy on the held-out domain before adaptation. Dashed lines mark the in-domain ceiling. Each model was trained once.
- **fig3_lodo_adaptation_curves** (`fig3_lodo_adaptation_curves.png`, `fig3_lodo_adaptation_curves.svg`): Accuracy on the held-out domain during fine-tuning, one panel per held-out domain. The dashed line marks 90% of the in-domain ceiling.
- **fig4_distance_vs_adaptation** (`fig4_distance_vs_adaptation.png`, `fig4_distance_vs_adaptation.svg`): Adaptation AUC against OTDD. Left: one point per (source, target) pair. Right: one point per held-out domain and starting model; points are offset horizontally by up to 0.05 so that overlapping methods stay visible.

_Generated by kd_report.py from results/*.json._
