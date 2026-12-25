"""Train the FP32 ResNet18 baseline on CIFAR-10.

Training may use MPS (Apple GPU) for speed; every *benchmark* in this project
runs on CPU. The trained weights are device-independent.

Hyperparameters (all fixed, seed 42):
    optimizer     SGD, momentum 0.9, nesterov
    lr            0.1, cosine annealing to 0
    weight decay  5e-4
    batch size    128
    epochs        30
    augmentation  random crop (pad 4) + horizontal flip
"""

import argparse
import json
import time

import torch
import torch.nn as nn

from data import test_loader, train_loader
from model import build_model

SEED = 42


def set_seed(seed: int = SEED) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():          # Colab / any NVIDIA box
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple silicon
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="checkpoints/resnet18_fp32.pt")
    p.add_argument("--log", default="results/train_log.json")
    args = p.parse_args()

    set_seed()
    device = pick_device(args.device)
    print(f"[train] device={device} epochs={args.epochs} seed={SEED}")

    tl = train_loader(args.batch_size)
    vl = test_loader()

    model = build_model().to(device)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        nesterov=True,
        weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    history = []
    best = 0.0
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        running, seen, t0 = 0.0, 0, time.time()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
            seen += y.numel()
        sched.step()

        acc = evaluate(model, vl, device)
        rec = {
            "epoch": epoch + 1,
            "train_loss": running / seen,
            "test_acc": acc,
            "lr": sched.get_last_lr()[0],
            "epoch_seconds": time.time() - t0,
        }
        history.append(rec)
        print(
            f"[train] epoch {epoch + 1:3d}/{args.epochs}  "
            f"loss {rec['train_loss']:.4f}  test_acc {acc:.2f}%  "
            f"({rec['epoch_seconds']:.1f}s)"
        )

        if acc > best:
            best = acc
            torch.save(model.state_dict(), args.out)

    total = time.time() - t_start
    print(f"[train] done in {total / 60:.1f} min. best test_acc={best:.2f}% -> {args.out}")

    with open(args.log, "w") as f:
        json.dump(
            {
                "seed": SEED,
                "device": str(device),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "optimizer": "SGD momentum=0.9 nesterov weight_decay=%g" % args.weight_decay,
                "scheduler": "CosineAnnealingLR",
                "augmentation": "RandomCrop(32,padding=4) + RandomHorizontalFlip",
                "best_test_acc": best,
                "total_train_seconds": total,
                "history": history,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
