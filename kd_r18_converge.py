"""ResNet-18 ablation, phase 2: the shared convergence protocol (kd_converge.py) with a ResNet-18.

  python kd_r18_converge.py --init models/r18_in1k_kd-vitb_T4_w0.5_src-clipart+sketch_man50_20ep_s0.pt       --target real --manifest shared_manifest.json
  python kd_r18_converge.py --init none --target real --manifest shared_manifest.json   # no transfer

Identical to kd_converge.py (50/class target train, 2,000 test images, AdamW backbone 3e-5 / head 1e-3,
wd 0.05, batch 64, 100-step warm-up then constant lr, evaluation every 100 steps, stop when the last 2 epochs
gain < 0.5 points or after 10 epochs, converged_at = first step >= 95% of the best accuracy), except:
- model: torchvision resnet18; a phase-1 checkpoint is loaded whole, including its 345-way head
- --init none: ImageNet resnet18 with the same new head that phase 1 starts from (no-transfer baseline)
Output: results/converge_<name>_to-<target>_manifest.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import kd_common as K
from kd_r18_train import pretrained_init

WARMUP_STEPS = 100
CONVERGE_FRAC = 0.95
MIN_GAIN = 0.5


@torch.no_grad()
def accuracy(model, X, Y):
    model.eval()
    hits = 0
    for j in range(0, len(X), K.EVAL_BATCH):
        with torch.autocast("cuda", torch.bfloat16):
            hits += (model(K.norm(X[j:j + K.EVAL_BATCH]).contiguous(memory_format=torch.channels_last)).argmax(1) == Y[j:j + K.EVAL_BATCH]).sum().item()
    model.train()
    return 100 * hits / len(Y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="none", help="checkpoint path, or 'none' for the pretrained backbone only")
    p.add_argument("--name", help="label used in the output file name (default: checkpoint stem)")
    p.add_argument("--target", default="clipart", choices=K.DOMAINS)
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--patience", type=float, default=2)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--manifest", help="shared image manifest (JSON with domains/<d>/train and /test file lists); "
                                      "if given, the target train and test images are read from it")
    a = p.parse_args()
    name = a.name or (Path(a.init).stem if a.init != "none" else f"r18_in1k_none_s{a.seed}")
    tag = "_manifest" if a.manifest else ""
    out = K.RESULTS / f"converge_{name}_to-{a.target}{tag}{'' if a.seed == 0 else f'_s{a.seed}'}.json"
    if out.exists():
        K.log(f"exists, skipping: {out.name}")
        return

    torch.manual_seed(a.seed)
    if a.manifest:
        man = json.loads(Path(a.manifest).read_text())["domains"][a.target]
        test = [(p_, int(y_)) for p_, y_ in man["test"]]
        man_train = [(p_, int(y_)) for p_, y_ in man["train"]]
    else:
        test = K.test_items(a.target, 2000, 0)
    xs, ys = [], []
    for x, y in K.test_loader(test):
        xs.append(x.cuda())
        ys.append(y.cuda())
    X, Y = torch.cat(xs), torch.cat(ys)

    model = pretrained_init(0)
    if a.init != "none":
        model.load_state_dict(torch.load(a.init, map_location="cpu"), strict=True)
        rep = {"loaded": a.init, "strict": True}
    else:
        rep = {"loaded": "ImageNet resnet18 + fresh head (models/resnet18_in1k_init_s0.pt)"}
    items = man_train if a.manifest else K.DomainNet(a.target, "train", per_class=a.per_class, seed=0).items
    eval_every = a.eval_every
    if K.SMOKE:
        items, eval_every = items[::20], 5
    per_ep = len(items) // K.BATCH
    max_steps = a.max_epochs * per_ep
    train = K.view_loader(items, np.arange(len(items)), a.max_epochs + 1, seed=a.seed, view_seed=a.seed)

    head = list(model.fc.parameters())
    hid = {id(q) for q in head}
    body = [q for q in model.parameters() if id(q) not in hid]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / WARMUP_STEPS, 1))
    window = int(a.patience * per_ep)

    curve = [[0, accuracy(model, X, Y)]]
    K.log(f"{name} -> {a.target}: {len(items)} train images, {per_ep} steps/epoch, start acc {curve[0][1]:.2f}")
    step, done, t0 = 0, False, time.time()
    model.train()
    for x, y, _, _ in train:
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(K.norm(x.cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)).float(), y.cuda(non_blocking=True))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        if step % eval_every == 0:
            curve.append([step, accuracy(model, X, Y)])
            K.log(f"step {step} acc {curve[-1][1]:.2f} | {(time.time() - t0) / 60:.1f} min")
            old = [acc for s, acc in curve if s <= step - window]
            done = step >= max_steps or bool(old) and max(acc for s, acc in curve if s > step - window) < max(old) + MIN_GAIN
        if done:
            break
    if not done:  # loader ran out before a stop (only possible in smoke tests)
        curve.append([step, accuracy(model, X, Y)])

    plateau = max(acc for _, acc in curve)
    K.save_json(out, {
        "args": vars(a), "name": name, "steps_per_epoch": per_ep, "plateau": plateau,
        "converged_at": next(s for s, acc in curve if acc >= CONVERGE_FRAC * plateau), "curve": curve,
        "protocol": "converge.py (fine-tuning branch): 50/class target train, 2000 test images, warm-up 100 then "
                    "constant lr, eval every 100, stop when last 2 epochs gain < 0.5 pts or 10 epochs, "
                    "converged_at = first step >= 95% of plateau",
        "model": "torchvision resnet18", "n_train": len(items), "n_test": len(Y), "stopped_at": step, "init_load": rep,
        "sec": round(time.time() - t0)})
    K.log(f"done: plateau {plateau:.2f}, converged at step {next(s for s, acc in curve if acc >= CONVERGE_FRAC * plateau)}, "
          f"stopped at {step}")


if __name__ == "__main__":
    main()
