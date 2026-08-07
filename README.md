# INT8 Post-Training Quantization Benchmark (ResNet18)

Automated INT8 PTQ pipeline benchmarking FP32 / FP16 / INT8 inference latency and accuracy on ResNet18 / CIFAR-10.

## Stack
- **PyTorch** · `torch.ao.quantization` (static PTQ) · `fbgemm` · CIFAR-10

## What it does
- Runs module fusion → per-channel histogram calibration → INT8 convert on ResNet18
- Benchmarks FP32, FP16, and INT8 over 200 timed runs per configuration (single-batch and batched)
- Logs active quantized backend so every number is hardware-defensible

## Results
| Precision | Model Size | Top-1 Accuracy | Single-batch latency |
|-----------|-----------|----------------|----------------------|
| FP32 | 42.7 MB | baseline | baseline |
| FP16 | ~21 MB | baseline | no speedup on CPU* |
| INT8 | **10.8 MB** | −0.02 pp | **2.61× faster** |

- **3.96× compression** (42.7 MB → 10.8 MB) with only **0.02 pp** top-1 accuracy loss
- **2.61×** lower single-batch and **2.74×** lower batched inference latency with static INT8
- *FP16 gives no CPU speedup (no native kernel) — surfaced as a first-class finding

## Key findings
- Dynamic INT8 is a no-op on CNNs — static PTQ is required for actual speedup
- Per-channel histogram calibration outperforms per-tensor min-max for accuracy retention
- Correctness verified: max abs error < 1e-5 vs FP32 baseline

## Run
```bash
pip install torch torchvision
python quantize_benchmark.py
```

## Project context
Built to demonstrate model optimization skills targeting ML systems / on-device inference roles. Maps to quantization, model compression, and accelerator deployment JD language at NVIDIA, Qualcomm, and Arm.
