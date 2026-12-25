#!/usr/bin/env bash
# Full reproduction, start to finish. Assumes .venv exists (see README).
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
mkdir -p results checkpoints data

echo "=== 1/3 train FP32 baseline ==="
$PY train_baseline.py --epochs 30 2>&1 | tee results/train_stdout.log

echo "=== 2/3 quantize + benchmark ==="
$PY benchmark.py --runs 200 --warmup 30 2>&1 | tee results/benchmark_stdout.log

echo "=== 3/3 plots ==="
$PY plot_results.py 2>&1 | tee results/plot_stdout.log

echo "Done. See results/comparison.csv and results/benchmark.json"
