"""Produce the FP16 / INT8-dynamic / INT8-static variants of the FP32 baseline.

Backend note: this machine is arm64 (Apple silicon), so the only quantized
engine available is **qnnpack**. fbgemm (the x86 backend) is not present.
`torch.backends.quantized.supported_engines` is recorded in the results file
because quantized latency is backend-specific and the number is meaningless
without it.
"""

import copy

import torch
import torch.ao.quantization as tq
import torch.nn as nn

from data import calibration_loader
from model import build_model

def pick_qengine() -> str:
    """Choose the quantized backend available on THIS machine.

    arm64 (Apple silicon, most phones/SBCs) -> qnnpack
    x86_64 (Colab/most servers)             -> fbgemm

    The two backends produce genuinely different latency, so whichever one was
    used is recorded alongside every number. Never compare a qnnpack figure to
    an fbgemm figure and call it a speedup.
    """
    supported = list(torch.backends.quantized.supported_engines)
    for preferred in ("fbgemm", "qnnpack"):
        if preferred in supported:
            return preferred
    raise RuntimeError(f"no usable quantized engine; supported={supported}")


QENGINE = pick_qengine()


def load_fp32(ckpt: str = "checkpoints/resnet18_fp32.pt") -> nn.Module:
    model = build_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model


def make_fp16(fp32: nn.Module) -> nn.Module:
    """Straight `.half()` cast. Kept on CPU deliberately -- see README: CPU FP16
    is generally *not* accelerated, and measuring that is one of the findings."""
    return copy.deepcopy(fp32).half().eval()


def make_int8_dynamic(fp32: nn.Module) -> nn.Module:
    """Dynamic quantization of nn.Linear only.

    For a ResNet18 this touches exactly one layer (the final fc), so the
    expected effect is near-zero. That is a real, reportable property of
    dynamic quantization on convolutional networks, not a misconfiguration.
    """
    torch.backends.quantized.engine = QENGINE
    return tq.quantize_dynamic(
        copy.deepcopy(fp32).eval(), {nn.Linear}, dtype=torch.qint8
    )


def make_int8_static(
    fp32: nn.Module, n_calib: int = 512, verbose: bool = True
) -> tuple[nn.Module, dict]:
    """Full eager-mode static PTQ: fuse -> observe -> calibrate -> convert."""
    torch.backends.quantized.engine = QENGINE

    model = copy.deepcopy(fp32).eval()
    model.fuse_model(is_qat=False)  # conv+bn+relu -> single fused op
    model.qconfig = tq.get_default_qconfig(QENGINE)
    tq.prepare(model, inplace=True)

    # Calibrate on training images only. Never the test set.
    loader = calibration_loader(n_calib)
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            model(x)
            n += x.shape[0]
    if verbose:
        print(f"[quantize] calibrated static INT8 on {n} training images")

    tq.convert(model, inplace=True)
    meta = {
        "backend": QENGINE,
        "calibration_images": n,
        "qconfig": str(tq.get_default_qconfig(QENGINE)),
        "fusion": "conv+bn(+relu) fused via QuantizableResNet.fuse_model(is_qat=False)",
    }
    return model, meta


def build_all(ckpt: str = "checkpoints/resnet18_fp32.pt") -> tuple[dict, dict]:
    fp32 = load_fp32(ckpt)
    static_int8, meta = make_int8_static(fp32)
    variants = {
        "FP32": fp32,
        "FP16": make_fp16(fp32),
        "INT8-dynamic": make_int8_dynamic(fp32),
        "INT8-static": static_int8,
    }
    return variants, meta


if __name__ == "__main__":
    import os

    os.makedirs("checkpoints", exist_ok=True)
    variants, meta = build_all()
    print(f"[quantize] supported engines: {torch.backends.quantized.supported_engines}")
    for name, m in variants.items():
        path = f"checkpoints/resnet18_{name.replace('-', '_').lower()}.pt"
        torch.save(m.state_dict(), path)
        size = os.path.getsize(path) / (1024 * 1024)
        print(f"[quantize] {name:14s} -> {path}  ({size:.2f} MB)")
    print(f"[quantize] meta: {meta}")
