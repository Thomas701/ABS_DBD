"""PyTorch definitions shared between training (train.py) and live inference with PyTorch or
TensorRT. Settings without PyTorch live in qte_config.py (re-exported here)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from qte_config import (APP_DIR, CLASSES, COLORS, CROP_AT_REF, INPUT_SIZE, LABELS,  # noqa: F401
                        REF_HEIGHT, crop_size_for, default_model_path)
import qte_config

MEAN = torch.tensor(qte_config.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(qte_config.STD).view(1, 3, 1, 1)


def build_model(pretrained: bool = True) -> nn.Module:
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


_NORM = {}  # device -> (mean, std): avoids a host-to-device copy on every frame


def preprocess(batch_uint8: torch.Tensor, size: int = None) -> torch.Tensor:
    """(N,3,H,W) uint8 RGB on any device -> normalized float (N,3,size,size)."""
    size = size or INPUT_SIZE
    x = batch_uint8.float() / 255.0
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear",
                          antialias=True, align_corners=False)
    norm = _NORM.get(x.device)
    if norm is None:
        norm = _NORM[x.device] = (MEAN.to(x.device), STD.to(x.device))
    return (x - norm[0]) / norm[1]
