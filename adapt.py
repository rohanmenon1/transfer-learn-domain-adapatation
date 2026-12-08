import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import NUM_CLASSES, NUM_WORKERS, TEST_TF, TRAIN_TF, DomainNet, backbone, linear_probe


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--init", default="none")
    p.add_argument("--target", default="clipart")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p.parse_args()


@torch.no_grad()
def accuracy(model, test_X, test_Y, total_len):
    model.eval()
    with torch.autocast("cuda", torch.bfloat16):
        hits = sum((model(x).argmax(1) == y).sum().item() for x, y in zip(test_X, test_Y))
    model.train()
    return 100 * hits / total_len


def main():
    args = parse_args()
    out = Path(f"results/adapt_{args.init}_to-{args.target}_k{args.k}.json")
    runs = json.loads(out.read_text())["runs"] if out.exists() else {}
    evals = sorted({0, *range(10, 101, 10), *range(150, args.steps + 1, 50)})

    test = DataLoader(DomainNet(args.target, "test", per_class=20, seed=7), batch_size=256, num_workers=NUM_WORKERS)
    X, Y = zip(*[(x.cuda().bfloat16(), y.cuda()) for x, y in test])
    total_test_len = len(test.dataset)

    for seed in args.seeds:
        if str(seed) in runs:
            continue
        torch.manual_seed(seed)
        model = backbone(args.backbone, NUM_CLASSES)
        shots = DomainNet(args.target, "train", per_class=args.k, seed=1000 + seed)
        if args.init == "none":
            shots.tf = TEST_TF
            linear_probe(model, shots)
            shots.tf = TRAIN_TF
        else:
            model.load_state_dict(torch.load(f"models/{args.init}.pt"))
        train = DataLoader(
            shots,
            batch_size=64,
            shuffle=True,
            drop_last=True,
            num_workers=NUM_WORKERS,
            persistent_workers=(NUM_WORKERS > 0),
        )
        head = list(model.get_classifier().parameters())
        body = [q for q in model.parameters() if all(q is not h for h in head)]
        opt = torch.optim.AdamW([{"params": body, "lr": 3e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
        warmup = len(train)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / args.steps))))
        curve = [[0, accuracy(model, X, Y, total_test_len)]]
        step = 0
        while step < args.steps:
            for x, y in train:
                with torch.autocast("cuda", torch.bfloat16):
                    loss = F.cross_entropy(model(x.cuda()).float(), y.cuda())
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                if step in evals:
                    curve.append([step, accuracy(model, X, Y, total_test_len)])
                    print(seed, curve[-1], flush=True)
                if step == args.steps:
                    break

        peak_accuracy = max(a for _, a in curve)
        thresh_95 = 0.95 * peak_accuracy
        converged_at_step = next((s for s, a in curve if a >= thresh_95), None)
        history = [{"step": s, "test_accuracy": a} for s, a in curve]

        runs[str(seed)] = {
            "curve": curve,
            "initial_accuracy": curve[0][1],
            "final_accuracy": curve[-1][1],
            "peak_accuracy": peak_accuracy,
            "converged_at_step": converged_at_step,
            "history": history,
        }

        primary_key = "0" if "0" in runs else str(args.seeds[0])
        primary_run = runs.get(primary_key, {})

        source_1, source_2, experiment = None, None, None
        if args.init != "none":
            for part in args.init.split("_"):
                if "+" in part:
                    s_parts = part.split("+")
                    if len(s_parts) == 2:
                        source_1, source_2 = s_parts
                        experiment = f"{source_1}_{source_2}"
                        break

        args_dict = vars(args).copy()
        if experiment:
            args_dict["experiment"] = experiment
            args_dict["source_1"] = source_1
            args_dict["source_2"] = source_2

        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({
            "args": args_dict,
            "domain": args.target,
            "source_1": source_1,
            "source_2": source_2,
            "experiment": experiment,
            "pair_label": f"{source_1}+{source_2}" if source_1 and source_2 else args.init,
            "steps_per_epoch": len(train),
            "initial_accuracy": primary_run.get("initial_accuracy", curve[0][1]),
            "final_accuracy": primary_run.get("final_accuracy", curve[-1][1]),
            "peak_accuracy": primary_run.get("peak_accuracy", peak_accuracy),
            "converged_at_step": primary_run.get("converged_at_step", converged_at_step),
            "history": primary_run.get("history", history),
            "runs": runs,
        }, indent=2))


if __name__ == "__main__":
    main()
