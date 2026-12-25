"""CIFAR-10 adapted, quantization-ready ResNet18.

We start from torchvision's *quantizable* ResNet18 (which already carries
QuantStub/DeQuantStub and a `fuse_model()` implementation) and swap the ImageNet
stem for a CIFAR stem:

  conv1: 7x7 stride 2  ->  3x3 stride 1   (32x32 inputs are too small for a
                                           stride-2 7x7 conv)
  maxpool: 3x3 stride 2 -> Identity       (same reason)

Layer *names* are preserved, so `fuse_model()` still finds conv1/bn1/relu and
every conv/bn/relu inside the BasicBlocks.
"""

import torch
import torch.nn as nn
from torchvision.models.quantization import resnet18 as quantizable_resnet18


def build_model(num_classes: int = 10) -> nn.Module:
    model = quantizable_resnet18(weights=None, quantize=False, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def model_size_mb(model: nn.Module, path: str) -> float:
    """Serialize the model's state_dict and report the on-disk size in MB.

    Measured from the actual file, never computed analytically -- quantized
    tensors carry scale/zero-point metadata that a theoretical count misses.
    """
    torch.save(model.state_dict(), path)
    import os

    return os.path.getsize(path) / (1024 * 1024)
