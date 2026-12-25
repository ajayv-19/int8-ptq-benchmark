"""Latency + accuracy benchmark across FP32 / FP16 / INT8-dynamic / INT8-static.

Measurement rules (kept strict so the numbers are defensible):
  * CPU only. Thread count pinned and recorded.
  * Only the `model(x)` forward pass is timed. Data loading, preprocessing,
    normalization and `.to(dtype)` casts all happen *before* the timer starts.
  * Warmup iterations are discarded.
  * Every individual timing sample is written to disk before any aggregation,
    so p50/p95 can be recomputed and nothing is rounded away.
  * Accuracy is measured on the full 10,000-image CIFAR-10 test set.
"""

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np
import torch

from data import test_loader
from quantize import build_all

TORCH_THREADS = 4  # pinned for reproducibility; machine has more cores


def cpu_name() -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        return platform.processor() or "unknown"


def hardware_info() -> dict:
    return {
        "cpu": cpu_name(),
        "arch": platform.machine(),
        "logical_cores": os.cpu_count(),
        "torch_threads": TORCH_THREADS,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "quantized_engine": torch.backends.quantized.engine,
        "supported_engines": list(torch.backends.quantized.supported_engines),
    }


@torch.no_grad()
def measure_latency(
    model, batch_size: int, dtype: torch.dtype, n_runs: int = 200, warmup: int = 30
) -> tuple[list[float], str | None]:
    """Return (per-run latency in ms, error-or-None)."""
    x = torch.randn(batch_size, 3, 32, 32, dtype=dtype)
    try:
        for _ in range(warmup):
            model(x)
    except Exception as e:  # e.g. an op with no CPU half kernel
        return [], f"{type(e).__name__}: {e}"

    samples = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples, None


@torch.no_grad()
def measure_accuracy(model, dtype: torch.dtype) -> tuple[float, str | None]:
    loader = test_loader(batch_size=256, workers=2)
    correct = total = 0
    try:
        for x, y in loader:
            if dtype != torch.float32:
                x = x.to(dtype)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
    except Exception as e:
        return float("nan"), f"{type(e).__name__}: {e}"
    return 100.0 * correct / total, None


def summarize(samples: list[float]) -> dict:
    if not samples:
        return {}
    a = np.array(samples)
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std(ddof=1)),
        "min_ms": float(a.min()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


DTYPES = {
    "FP32": torch.float32,
    "FP16": torch.float16,
    "INT8-dynamic": torch.float32,  # inputs stay FP32; weights are int8
    "INT8-static": torch.float32,  # QuantStub handles the input quantization
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    p.add_argument("--out", default="results/benchmark.json")
    p.add_argument("--raw", default="results/latency_raw.json")
    args = p.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(TORCH_THREADS)

    print("[bench] building model variants ...")
    variants, quant_meta = build_all()

    hw = hardware_info()
    print(f"[bench] hardware: {hw['cpu']} ({hw['arch']}), "
          f"{hw['logical_cores']} cores, torch threads={hw['torch_threads']}")
    print(f"[bench] quantized engine: {hw['quantized_engine']}")

    os.makedirs("results", exist_ok=True)
    results, raw = {}, {}

    for name, model in variants.items():
        model.eval()
        dtype = DTYPES[name]
        entry: dict = {"dtype": str(dtype)}

        ckpt = f"results/_size_{name.replace('-', '_').lower()}.pt"
        torch.save(model.state_dict(), ckpt)
        entry["size_mb"] = os.path.getsize(ckpt) / (1024 * 1024)
        os.remove(ckpt)

        acc, acc_err = measure_accuracy(model, dtype)
        entry["accuracy_pct"] = acc
        if acc_err:
            entry["accuracy_error"] = acc_err

        entry["latency"] = {}
        raw[name] = {}
        for bs in args.batch_sizes:
            samples, err = measure_latency(model, bs, dtype, args.runs, args.warmup)
            raw[name][f"bs{bs}"] = samples
            if err:
                entry["latency"][f"bs{bs}"] = {"error": err}
                print(f"[bench] {name:14s} bs={bs:<3d} FAILED: {err[:90]}")
            else:
                s = summarize(samples)
                entry["latency"][f"bs{bs}"] = s
                print(
                    f"[bench] {name:14s} bs={bs:<3d} "
                    f"p50={s['p50_ms']:8.3f}ms  p95={s['p95_ms']:8.3f}ms  "
                    f"mean={s['mean_ms']:8.3f}ms"
                )

        print(f"[bench] {name:14s} size={entry['size_mb']:.2f}MB  acc={acc:.2f}%")
        results[name] = entry

    # Deltas vs the FP32 baseline.
    base = results["FP32"]
    for name, e in results.items():
        e["size_reduction_pct"] = 100.0 * (1 - e["size_mb"] / base["size_mb"])
        e["compression_ratio"] = base["size_mb"] / e["size_mb"]
        if not np.isnan(e["accuracy_pct"]):
            e["accuracy_delta_pp"] = e["accuracy_pct"] - base["accuracy_pct"]
        for bs in args.batch_sizes:
            k = f"bs{bs}"
            cur, ref = e["latency"][k], base["latency"][k]
            if "p50_ms" in cur and "p50_ms" in ref:
                cur["speedup_vs_fp32"] = ref["p50_ms"] / cur["p50_ms"]
                cur["latency_reduction_pct"] = 100.0 * (1 - cur["p50_ms"] / ref["p50_ms"])

    payload = {
        "hardware": hw,
        "quantization_meta": quant_meta,
        "protocol": {
            "runs_per_config": args.runs,
            "warmup_iters": args.warmup,
            "timed_region": "model(x) forward pass only; casts/loading excluded",
            "accuracy_set": "CIFAR-10 test split, 10000 images",
            "latency_input": "torch.randn(bs,3,32,32) -- shape-representative synthetic input",
        },
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    with open(args.raw, "w") as f:
        json.dump(raw, f)
    print(f"[bench] wrote {args.out} and {args.raw}")

    write_csv(results, args.batch_sizes, "results/comparison.csv")


def write_csv(results: dict, batch_sizes, path: str) -> None:
    import csv

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["precision", "size_mb", "compression_ratio", "accuracy_pct", "accuracy_delta_pp"]
        for bs in batch_sizes:
            header += [f"p50_ms_bs{bs}", f"p95_ms_bs{bs}", f"speedup_bs{bs}"]
        w.writerow(header)
        for name, e in results.items():
            row = [
                name,
                f"{e['size_mb']:.3f}",
                f"{e['compression_ratio']:.3f}",
                f"{e['accuracy_pct']:.2f}",
                f"{e.get('accuracy_delta_pp', float('nan')):.2f}",
            ]
            for bs in batch_sizes:
                lat = e["latency"][f"bs{bs}"]
                if "p50_ms" in lat:
                    row += [
                        f"{lat['p50_ms']:.3f}",
                        f"{lat['p95_ms']:.3f}",
                        f"{lat['speedup_vs_fp32']:.3f}",
                    ]
                else:
                    row += ["ERROR", "ERROR", "ERROR"]
            w.writerow(row)
    print(f"[bench] wrote {path}")


if __name__ == "__main__":
    main()
