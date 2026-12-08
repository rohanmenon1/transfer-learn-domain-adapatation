import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from common import DOMAINS, NUM_CLASSES, NUM_WORKERS, DomainNet, accuracy, backbone, test_loader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--source", nargs="+", default=["real"])
    p.add_argument("--targets", nargs="+", default=DOMAINS)
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100, help="Evaluate every N optimizer steps (default: 100)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    model = backbone(args.backbone, NUM_CLASSES)
    train = DataLoader(
        ConcatDataset([DomainNet(s, "train", train=True, per_class=args.per_class, seed=args.seed) for s in args.source]),
        batch_size=64,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        persistent_workers=(NUM_WORKERS > 0),
    )

    head = list(model.get_classifier().parameters())
    body = [p for p in model.parameters() if all(p is not h for h in head)]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}], weight_decay=0.05)
    steps_per_epoch = len(train)
    steps, warmup = args.epochs * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))

    source_tag = "+".join(args.source)
    out = Path(f"results/ft_{args.backbone}_{source_tag}_pc{args.per_class}_s{args.seed}.json")
    out.parent.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    print(f"\n{'=' * 65}")
    print(f"[START] Fine-Tuning Pair: {source_tag} | Targets: {args.targets}")
    print(f"{'=' * 65}")
    print(f"Dataset: {len(train.dataset)} samples across {len(args.source)} sources ({len(train)} batches/epoch).", flush=True)

    def compute_metrics(history):
        summary = {}
        for d in args.targets:
            vals = [h[d] for h in history if d in h and h[d] is not None]
            if not vals:
                continue
            init_a = vals[0]
            final_a = vals[-1]
            peak_a = max(vals)
            thresh_95 = 0.95 * peak_a
            conv_step = next((h["step"] for h in history if d in h and h[d] is not None and h[d] >= thresh_95), None)
            summary[d] = {
                "initial_accuracy": init_a,
                "final_accuracy": final_a,
                "peak_accuracy": peak_a,
                "converged_at_step": conv_step,
            }
        return summary

    def save(**extra):
        summary = compute_metrics(history)
        extra_fields = {"targets_summary": summary, "steps_per_epoch": steps_per_epoch}
        args_dict = vars(args).copy()

        if len(args.source) == 2:
            s1, s2 = args.source[0], args.source[1]
            exp = f"{s1}_{s2}"
            args_dict["experiment"] = exp
            args_dict["source_1"] = s1
            args_dict["source_2"] = s2
            extra_fields["source_1"] = s1
            extra_fields["source_2"] = s2
            extra_fields["experiment"] = exp
            extra_fields["pair_label"] = f"{s1}+{s2}"

        if len(args.targets) == 1:
            tgt = args.targets[0]
            extra_fields["domain"] = tgt
            extra_fields.update(summary.get(tgt, {}))

        out.write_text(json.dumps({"args": args_dict, "history": history, **extra_fields, **extra}, indent=2))

        if len(args.targets) > 1:
            for tgt in args.targets:
                tgt_out = Path(f"results/ft_{args.backbone}_{source_tag}_to-{tgt}_pc{args.per_class}_s{args.seed}.json")
                tgt_history = [
                    {
                        "step": h["step"],
                        "epoch": h["epoch"],
                        "train_loss": h.get("train_loss"),
                        "train_accuracy": h.get("train_accuracy"),
                        "test_accuracy": h[tgt],
                    }
                    for h in history if tgt in h and h[tgt] is not None
                ]
                tgt_data = {
                    "args": args_dict,
                    "domain": tgt,
                    "source_1": extra_fields.get("source_1"),
                    "source_2": extra_fields.get("source_2"),
                    "experiment": extra_fields.get("experiment"),
                    "pair_label": extra_fields.get("pair_label", source_tag),
                    "steps_per_epoch": steps_per_epoch,
                    **summary.get(tgt, {}),
                    "history": tgt_history,
                    **extra,
                }
                tgt_out.write_text(json.dumps(tgt_data, indent=2))

    subsets = {d: test_loader(d, 2000, args.seed) for d in args.targets}
    Path("models").mkdir(exist_ok=True)
    last = Path(f"models/{out.stem}_last.pt")
    history = []
    global_step = 0
    start_epoch = 1

    if last.exists():
        print(f"Resuming from checkpoint {last}...", flush=True)
        ckpt = torch.load(last)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        history = ckpt["history"]
        global_step = ckpt.get("global_step", history[-1]["step"] if history else 0)
        start_epoch = (history[-1]["epoch"] + 1) if history else 1
        print(f"Resumed at global step {global_step}, starting epoch {start_epoch}.", flush=True)
    else:
        print("Evaluating step 0 baseline accuracies across target domains...", flush=True)
        init_accs = {d: accuracy(model, l) for d, l in subsets.items()}
        init_rec = {
            "step": 0,
            "epoch": 0,
            "train_loss": None,
            "train_accuracy": None,
            **init_accs,
        }
        if len(args.targets) == 1:
            init_rec["test_accuracy"] = init_accs[args.targets[0]]
        history.append(init_rec)
        acc_str = " | ".join(f"{d}: {v*100:.2f}%" for d, v in init_accs.items())
        print(f"[Init] Step 0 Baselines: {acc_str}", flush=True)
        save()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_idx, (x, y) in enumerate(train, start=1):
            x_dev, y_dev = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(x_dev)
                loss = F.cross_entropy(logits.float(), y_dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            global_step += 1

            total_loss += loss.item() * y.size(0)
            total_correct += (logits.argmax(1) == y_dev).sum().item()
            total_samples += y.size(0)

            if global_step % 20 == 0 or (args.eval_every and global_step % args.eval_every == 0):
                current_train_loss = total_loss / total_samples
                current_train_acc = total_correct / total_samples
                print(
                    f"[{source_tag}] Epoch {epoch}/{args.epochs} (batch {batch_idx}/{len(train)}) | "
                    f"Step {global_step} | Loss: {loss.item():.4f} (Avg: {current_train_loss:.4f}) | "
                    f"Train Acc: {current_train_acc * 100:.2f}%",
                    flush=True,
                )

            if args.eval_every and (global_step % args.eval_every == 0):
                eval_accs = {d: accuracy(model, l) for d, l in subsets.items()}
                rec = {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": total_loss / total_samples,
                    "train_accuracy": total_correct / total_samples,
                    **eval_accs,
                }
                if len(args.targets) == 1:
                    rec["test_accuracy"] = eval_accs[args.targets[0]]
                history.append(rec)
                acc_str = " | ".join(f"{d}: {v*100:.2f}%" for d, v in eval_accs.items())
                print(f"--> [EVAL Step {global_step}] {acc_str}", flush=True)
                save()
                model.train()

        if not history or history[-1]["step"] != global_step:
            eval_accs = {d: accuracy(model, l) for d, l in subsets.items()}
            rec = {
                "step": global_step,
                "epoch": epoch,
                "train_loss": total_loss / total_samples,
                "train_accuracy": total_correct / total_samples,
                **eval_accs,
            }
            if len(args.targets) == 1:
                rec["test_accuracy"] = eval_accs[args.targets[0]]
            history.append(rec)
            acc_str = " | ".join(f"{d}: {v*100:.2f}%" for d, v in eval_accs.items())
            print(f"--> [Epoch {epoch} Complete] Step {global_step} | {acc_str}", flush=True)
            save()

        torch.save({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "history": history,
            "global_step": global_step,
        }, last)
        print(f"[CHECKPOINT] Saved epoch {epoch} state to {last}", flush=True)

    final_model_path = Path(f"models/{out.stem}.pt")
    torch.save(model.state_dict(), final_model_path)
    save(complete=True)
    print(f"\n[SAVED] Final pair model saved to: {final_model_path}", flush=True)
    print(f"[SAVED] Results saved to: {out}", flush=True)

    if last.exists():
        last.unlink()


if __name__ == "__main__":
    main()
