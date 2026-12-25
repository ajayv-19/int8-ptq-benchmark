# INT8 Post-Training Quantization Benchmark

## Goal
Build a working benchmark that quantizes a small neural network from FP32 to FP16 and INT8, and measures the real latency/accuracy tradeoff across precisions on CPU. This targets JD language at Qualcomm, Arm, and Nvidia around "quantization," "on-device ML," and "model optimization for accelerators."

## Why this project maps to target JDs
Qualcomm/Arm postings explicitly mention "on-device ML deployment, quantization, and neural network optimization tools." This project should produce genuine, defensible numbers for exactly that skill.

## Tech stack
- Python 3.10+
- PyTorch (torch, torchvision)
- `torch.quantization` (or `torch.ao.quantization` in newer versions) for post-training static/dynamic quantization
- ONNX + onnxruntime (optional stretch goal, for cross-framework comparison)
- matplotlib for plotting latency/accuracy curves
- No GPU required — everything should run on CPU

## Dataset & model choice
- Use a small, fast-to-train model so the whole pipeline runs in under an hour end-to-end.
- Recommended: `torchvision.models.resnet18` (or resnet-tiny) fine-tuned on CIFAR-10, OR a small BERT-tiny / DistilBERT model fine-tuned on a small text classification dataset (e.g., SST-2 via HuggingFace `datasets`).
- Pick ONE model family, not both — vision (ResNet18/CIFAR-10) is the faster path if time-constrained.

## Step-by-step implementation plan
1. **Setup**: Create a virtualenv, install torch, torchvision, datasets (if NLP), onnxruntime, matplotlib.
2. **Baseline model**: Train or fine-tune the chosen model to a reasonable accuracy (document exact hyperparameters, epochs, seed).
3. **FP32 baseline benchmark**: Measure inference latency (mean + p95 over 100+ runs, batch size 1 and batch size 32) and accuracy on a held-out test set.
4. **FP16 conversion**: Convert model to FP16 (`.half()`), re-measure latency and accuracy on CPU (note: FP16 on CPU may not show speedup — document this honestly if true; this is itself a useful finding).
5. **INT8 dynamic quantization**: Use `torch.quantization.quantize_dynamic` on linear layers, re-measure latency and accuracy.
6. **INT8 static quantization**: Use full static quantization workflow (fuse modules, insert observers, calibrate on a subset of training data, convert). Re-measure latency and accuracy.
7. **Comparison table**: Produce a table with columns [Precision, Model Size (MB), Latency p50/p95 (ms), Accuracy (%), Accuracy Delta vs FP32].
8. **Plot**: Latency vs. accuracy tradeoff scatter/bar chart, saved as PNG.
9. **README**: Document setup, how to reproduce, exact numbers obtained, and any caveats (e.g., CPU-specific quantization backend used — fbgemm vs qnnpack).

## Deliverables
- `train_baseline.py` — trains/fine-tunes FP32 model, saves checkpoint
- `quantize.py` — applies FP16, dynamic INT8, static INT8 quantization
- `benchmark.py` — runs latency + accuracy benchmarks across all precisions, outputs results as CSV/JSON
- `plot_results.py` — generates comparison chart
- `README.md` — full writeup with actual obtained numbers, reproduction steps, hardware used (CPU model, since CPU affects latency numbers)
- `results/` folder with raw benchmark output logs
