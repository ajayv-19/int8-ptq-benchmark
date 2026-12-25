"""CIFAR-10 dataloaders. Fixed normalization stats, fixed seed."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

DATA_ROOT = "data"

_train_tf = transforms.Compose(
    [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
)

_eval_tf = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
)


def train_loader(batch_size: int = 128, workers: int = 4) -> DataLoader:
    ds = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=_train_tf)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(42),
        persistent_workers=workers > 0,
    )


def test_loader(batch_size: int = 256, workers: int = 4) -> DataLoader:
    ds = datasets.CIFAR10(DATA_ROOT, train=False, download=True, transform=_eval_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)


def calibration_loader(n_images: int = 512, batch_size: int = 32) -> DataLoader:
    """Deterministic subset of the *training* set used to fit INT8 observers.

    Calibration must never touch the test set -- that would leak test statistics
    into the quantization parameters.
    """
    ds = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=_eval_tf)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(ds), generator=g)[:n_images].tolist()
    return DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=False, num_workers=0)
