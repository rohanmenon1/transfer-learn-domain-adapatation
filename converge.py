import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import NUM_CLASSES, NUM_WORKERS, DomainNet, backbone


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default=None, help="Backbone architecture (default: infer from init or resnet18)")
    p.add_argument("--init", default="none")
    p.add_argument("--target", default="clipart")
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--patience", type=float, default=2)
    p.add_argument("--eval-every", type=int, default=100)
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
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    backbone_name = args.backbone
    if not backbone_name:
        if args.init and not args.init.startswith("none"):
            for b in ["resnet18", "resnet-18", "dinov3", "resnet50", "resnet", "dino", "deit"]:
                if b in args.init:
                    backbone_name = b
                    break
    if not backbone_name:
        backbone_name = "resnet18"

    is_none = args.init == "none" or args.init.startswith("none_")
    init_tag = args.init
    if args.init == "none" and backbone_name != "dinov3":
        init_tag = f"none_{backbone_name}"

    out = Path(f"results/converge_{init_tag}_to-{args.target}.json")
    model_out = Path(f"models/converge_{init_tag}_to-{args.target}.pt")
    last_ckpt = Path(f"models/converge_{init_tag}_to-{args.target}_last.pt")

    if out.exists():
        print(f"[SKIP] Results already exist: {out}", flush=True)
        raise SystemExit

    print(f"\n{'=' * 65}")
    print(f"[START] Target Adaptation: {init_tag} -> {args.target} (backbone: {backbone_name})")
    print(f"{'=' * 65}", flush=True)

    torch.manual_seed(0)
    print(f"Loading test dataset for {args.target}...", flush=True)
    test = DataLoader(DomainNet(args.target, "test", limit=2000), batch_size=256, num_workers=NUM_WORKERS)
    X, Y = zip(*[(x.cuda().bfloat16(), y.cuda()) for x, y in test])
    total_test_len = len(test.dataset)
    print(f"Loaded {total_test_len} test samples.", flush=True)

    model = backbone(backbone_name, NUM_CLASSES)
    data = DomainNet(args.target, "train", train=True, per_class=args.per_class)
    if not is_none:
        init_path = Path(f"models/{args.init}.pt")
        print(f"Loading initialization weights from {init_path}...", flush=True)
        model.load_state_dict(torch.load(init_path))
    else:
        print(f"Starting from pretrained {backbone_name} backbone (no source pair init).", flush=True)

    train = DataLoader(
        data,
        batch_size=64,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        persistent_workers=(NUM_WORKERS > 0),
    )
    print(f"Training dataset: {len(data)} samples ({len(train)} batches per epoch).", flush=True)

    head = list(model.get_classifier().parameters())
    body = [q for q in model.parameters() if all(q is not h for h in head)]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 100, 1))
    window = int(args.patience * len(train))

    curve = []
    step = 0
    start_epoch = 1

    if last_ckpt.exists():
        print(f"Resuming from checkpoint {last_ckpt}...", flush=True)
        ckpt = torch.load(last_ckpt)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        curve = ckpt.get("curve", [])
        step = ckpt.get("step", 0)
        start_epoch = (step // len(train)) + 1
        print(f"Resumed at step {step} (approx epoch {start_epoch}) with {len(curve)} evaluations.", flush=True)
    else:
        init_acc = accuracy(model, X, Y, total_test_len)
        curve = [[0, init_acc]]
        print(f"[Init] Step 0 Initial Accuracy on {args.target}: {init_acc:.2f}%", flush=True)

    done = False
    epoch = start_epoch
    while not done:
        for batch_idx, (x, y) in enumerate(train, start=1):
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(model(x.cuda()).float(), y.cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1

            if step % 20 == 0 or step % args.eval_every == 0:
                print(
                    f"[{args.target} from {args.init}] Epoch {epoch} (batch {batch_idx}/{len(train)}) | "
                    f"Step {step} | Loss: {loss.item():.4f}",
                    flush=True,
                )

            if step % args.eval_every == 0:
                test_acc = accuracy(model, X, Y, total_test_len)
                curve.append([step, test_acc])
                cur_peak = max(a for _, a in curve)
                print(
                    f"--> [EVAL Step {step}] {args.target} Test Acc: {test_acc:.2f}% | "
                    f"Peak so far: {cur_peak:.2f}% (Patience window: {window} steps)",
                    flush=True,
                )

                # Save intermediate checkpoint
                torch.save({
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step,
                    "curve": curve,
                }, last_ckpt)

                old = [a for s, a in curve if s <= step - window]
                done = (
                    step >= args.max_epochs * len(train)
                    or bool(old) and max(a for s, a in curve if s > step - window) < max(old) + 0.5
                )
                if done:
                    print(f"Convergence condition reached at step {step}!", flush=True)
                    break
        epoch += 1

    plateau = max(a for _, a in curve)
    thresh_95 = 0.95 * plateau
    converged_at_step = next((s for s, a in curve if a >= thresh_95), None)

    source_1, source_2, experiment = None, None, None
    if not is_none:
        for part in args.init.split("_"):
            if "+" in part:
                s_parts = part.split("+")
                if len(s_parts) == 2:
                    source_1, source_2 = s_parts
                    experiment = f"{source_1}_{source_2}"
                    break

    history = [
        {
            "step": s,
            "epoch": round(s / len(train), 3),
            "test_accuracy": a,
        }
        for s, a in curve
    ]

    args_dict = vars(args).copy()
    args_dict["backbone"] = backbone_name
    if experiment:
        args_dict["experiment"] = experiment
        args_dict["source_1"] = source_1
        args_dict["source_2"] = source_2

    out.write_text(json.dumps({
        "args": args_dict,
        "backbone": backbone_name,
        "domain": args.target,
        "source_1": source_1,
        "source_2": source_2,
        "experiment": experiment,
        "pair_label": f"{source_1}+{source_2}" if source_1 and source_2 else init_tag,
        "steps_per_epoch": len(train),
        "initial_accuracy": curve[0][1],
        "final_accuracy": curve[-1][1],
        "peak_accuracy": plateau,
        "converged_at_step": converged_at_step,
        "plateau": plateau,
        "converged_at": converged_at_step,
        "curve": curve,
        "history": history,
    }, indent=2))

    # Save final model weights
    torch.save(model.state_dict(), model_out)
    print(f"[DONE] Plateau: {plateau:.2f}% | 95% Converged Step: {converged_at_step}", flush=True)
    print(f"[SAVED] Final model saved to: {model_out}", flush=True)
    print(f"[SAVED] Results saved to: {out}", flush=True)

    if last_ckpt.exists():
        last_ckpt.unlink()


if __name__ == "__main__":
    main()
