"""ResNet-18 ablation, phase 1: ImageNet-pretrained ResNet-18 student distilled on two source domains.

  python kd_r18_train.py --domains clipart sketch --manifest shared_manifest.json

- student: torchvision resnet18 (IMAGENET1K_V1) with a new 345-way head (seeded; saved once as
  models/resnet18_in1k_init_s<seed>.pt so phase 2's no-transfer baseline starts from the same weights)
- teacher: the DINOv3 ViT-B source teacher of each image's own domain (as for the DINOv3 pair students), KD loss
  with T = 4, weight 0.5
- train images: the shared manifest's train lists (50 images per class) of both source domains
- recipe: AdamW (backbone lr 1e-4, head lr 1e-3, weight decay 0.05), batch 64, 100-step linear warm-up then a
  constant learning rate, 20 epochs, bf16
- after every epoch: accuracy on the manifest's 2,000 test images of all six domains
Output: models/<name>.pt (phase-2 input), results/<name>.json (per-epoch curve). Resumes from the last epoch.
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from torchvision.models import ResNet18_Weights, resnet18

import kd_common as K
from kd_common import DOMAINS, NUM_CLASSES
from kd_losses import LOSSES
from kd_train import VITB, src_teacher_name

REPO = Path(__file__).resolve().parent


class EpochOrder(Sampler):
    """Fixed, seeded order for epoch e; item code = e * BIG + index (fixes the augmented view)."""

    def __init__(self, n, e, seed):
        self.n, self.e, self.seed = n, e, seed

    def __len__(self):
        return self.n

    def __iter__(self):
        for j in np.random.default_rng([self.seed, self.e, 99]).permutation(self.n):
            yield int(self.e * K.BIG + j)


def run_name(a):
    x, y = sorted(a.domains)
    return f"r18_in1k_kd-vitb_T{a.T:g}_w{a.wkd:g}_src-{x}+{y}_man50_{a.epochs}ep_s{a.seed}"


def pretrained_init(seed):
    path = K.MODELS / f"resnet18_in1k_init_s{seed}.pt"
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    torch.manual_seed(seed)
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    if path.exists():
        m.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        torch.save(m.state_dict(), path)
    return m.cuda().to(memory_format=torch.channels_last)


def make_teacher(doms):
    teachers = {}
    for d in doms:
        tm = K.new_model(pretrained=False, name=VITB)
        K.load_init(tm, REPO / "models" / f"{src_teacher_name(d)}.pt")
        teachers[DOMAINS.index(d)] = tm.eval().requires_grad_(False)

    def fn(x, di):
        out = torch.empty(x.shape[0], NUM_CLASSES, device=x.device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for k, tm in teachers.items():
                m = di == k
                if m.any():
                    out[m] = tm(x[m]).float()
        return out
    return fn


@torch.no_grad()
def evaluate(model, tests):
    model.eval()
    acc = {}
    for d, (X, Y) in tests.items():
        hits = 0
        for i in range(0, len(Y), K.EVAL_BATCH):
            x = K.norm(X[i:i + K.EVAL_BATCH]).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                hits += (model(x).argmax(1).cpu() == Y[i:i + K.EVAL_BATCH]).sum().item()
        acc[d] = round(100.0 * hits / len(Y), 2)
    model.train()
    return acc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domains", nargs=2, choices=DOMAINS, required=True)
    p.add_argument("--manifest", required=True, help="shared image manifest (JSON with domains/<d>/train and /test)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--wkd", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    doms = sorted(a.domains)
    if doms[0] == doms[1]:
        raise SystemExit("--domains needs two different domains")
    targets = [d for d in DOMAINS if d not in doms]
    name = run_name(a)
    out, ckpt, final = K.RESULTS / f"{name}.json", K.MODELS / f"{name}_last.pt", K.MODELS / f"{name}.pt"
    if final.exists() and (K.load_json(out) or {}).get("complete"):
        K.log(f"already complete: {name}")
        return

    man = json.loads(open(a.manifest).read())["domains"]
    items, dom = [], []
    for d in doms:
        it = [(p_, int(y_)) for p_, y_ in man[d]["train"]]
        items += it
        dom += [DOMAINS.index(d)] * len(it)
    dom_t = torch.tensor(dom)
    tests = {}
    for d in DOMAINS:
        xs, ys = zip(*K.test_loader([(p_, int(y_)) for p_, y_ in man[d]["test"]]))
        tests[d] = (torch.cat(xs).cuda(), torch.cat(ys))
    per_ep = len(items) // K.BATCH
    K.log(f"{name}: {len(items)} train images ({per_ep} steps/epoch)")

    model = pretrained_init(a.seed)
    teacher = make_teacher(doms)
    loss_fn = functools.partial(LOSSES["kd"], T=a.T, w_ce=1.0 - a.wkd, w_kd=a.wkd)
    head = list(model.fc.parameters())
    hid = {id(q) for q in head}
    body = [q for q in model.parameters() if id(q) not in hid]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, 1.0))

    e = 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        curve, e = st["curve"], st["epoch"]
        K.log(f"resumed after epoch {e}")
    else:
        curve = [{"epoch": 0, "step": 0, **evaluate(model, tests)}]

    ds = K.ViewDS(items, a.seed)
    t0 = time.time()
    while e < a.epochs:
        te, tot = time.time(), 0.0
        dl = DataLoader(ds, batch_size=K.BATCH, sampler=EpochOrder(len(items), e, a.seed), drop_last=True,
                        num_workers=K.WORKERS, pin_memory=True)
        for x, y, i, _ in dl:
            x = K.norm(x.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
            zt = teacher(x, dom_t[i].cuda())
            with torch.autocast("cuda", torch.bfloat16):
                zs = model(x)
            loss, _ = loss_fn(zs.float(), zt, y.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        acc = evaluate(model, tests)
        e += 1
        row = {"epoch": e, "step": e * per_ep, "train_loss": round(tot / per_ep, 4),
               "source_mean": round(float(np.mean([acc[d] for d in doms])), 2),
               "heldout_mean": round(float(np.mean([acc[d] for d in targets])), 2), **acc,
               "epoch_min": round((time.time() - te) / 60, 2)}
        curve.append(row)
        K.log(f"epoch {e}/{a.epochs} loss {row['train_loss']:.3f} | source {row['source_mean']:.1f} "
              f"| held-out {row['heldout_mean']:.1f}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "curve": curve, "epoch": e}, ckpt)
        complete = e == a.epochs
        if complete:
            torch.save(model.state_dict(), final)
        K.save_json(out, {
            "name": name, "args": vars(a), "sources": doms, "targets": targets, "steps_per_epoch": per_ep,
            "n_train": len(items), "student": "torchvision resnet18 (IMAGENET1K_V1) + new 345-way head",
            "teacher": "DINOv3 ViT-B source teacher per domain",
            "recipe": f"AdamW body lr {a.lr} head lr {a.head_lr} wd {a.wd}, batch {K.BATCH}, "
                      f"{a.warmup}-step warm-up then constant lr",
            "curve": curve, "complete": complete, "sec": round(time.time() - t0)})
    K.log(f"done: {out}")


if __name__ == "__main__":
    main()
