"""Sanity-test a trained checkpoint. One command, no arguments needed.

    .venv/bin/python test_checkpoint.py
    .venv/bin/python test_checkpoint.py --ckpt path/to/other.pt --quick

Reports top-1 accuracy on the CIFAR-10 test split plus a single-image latency
figure, so you can confirm a downloaded .pt file is intact and behaves as
expected before spending time on the full benchmark.
"""

import argparse
import time

import torch

from data import test_loader
from model import build_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/resnet18_fp32.pt")
    p.add_argument("--quick", action="store_true",
                   help="evaluate on the first 1000 test images only")
    args = p.parse_args()

    torch.set_num_threads(4)

    model = build_model()
    state = torch.load(args.ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True), None
    model.eval()

    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"[test] loaded {args.ckpt}")
    print(f"[test] parameters: {n_params:,}")

    limit = 1000 if args.quick else None
    correct = total = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in test_loader(batch_size=256, workers=2):
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            if limit and total >= limit:
                break
    elapsed = time.perf_counter() - t0

    print(f"[test] top-1 accuracy: {100.0 * correct / total:.2f}%  "
          f"({correct}/{total} images, {elapsed:.1f}s)")

    # quick single-image latency, just to confirm the model runs sensibly
    x1 = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        for _ in range(10):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(50):
            model(x1)
        ms = (time.perf_counter() - t0) / 50 * 1000
    print(f"[test] batch-1 CPU latency (mean of 50): {ms:.2f} ms")
    print("[test] checkpoint OK")


if __name__ == "__main__":
    main()
