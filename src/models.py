"""Approved model architectures for the project.

E0 — ScratchCNN: 4 convolutional blocks (Conv3x3 -> BN -> ReLU -> MaxPool2x2),
channels 32 -> 64 -> 128 -> 256, Global Average Pooling, Dropout(0.3),
Linear(256 -> 10). Random initialization; 391,466 trainable parameters.

E1 — Fine-tuned ResNet-18: torchvision ResNet-18 with ImageNet-1K V1 pretrained
weights, final fully connected layer replaced by Linear(512 -> 10), full
fine-tuning (all layers trainable; 11,181,642 trainable parameters).
"""
from __future__ import annotations

import torch
from torch import nn
import torchvision
from torchvision.models import ResNet18_Weights

MODEL_NAMES: tuple[str, ...] = ("scratchcnn", "resnet18")
NUM_CLASSES: int = 10


class ScratchCNN(nn.Module):
    """From-scratch baseline CNN (approved Stage 4B Step 1 architecture)."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3 x 224 x 224 -> 32 x 112 x 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 32 x 112 x 112 -> 64 x 56 x 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 64 x 56 x 56 -> 128 x 28 x 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4: 128 x 28 x 28 -> 256 x 14 x 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """ResNet-18 with a 10-class head; full fine-tuning (all layers trainable)."""
    if pretrained:
        model = torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = torchvision.models.resnet18(weights=None)
    in_features = model.fc.in_features  # 512
    model.fc = nn.Linear(in_features, num_classes)
    # Full fine-tuning: every parameter (backbone + new head) is trainable.
    for param in model.parameters():
        param.requires_grad = True
    return model


def build_model(model_name: str, num_classes: int = NUM_CLASSES, pretrained_resnet: bool = True) -> nn.Module:
    """Construct one of the two approved models by name."""
    if model_name == "scratchcnn":
        return ScratchCNN(num_classes=num_classes)
    if model_name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained_resnet)
    raise ValueError(f"Unknown model_name={model_name!r}; expected one of {MODEL_NAMES}")


def count_trainable_parameters(model: nn.Module) -> int:
    """Number of scalar parameters with requires_grad=True."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_total_parameters(model: nn.Module) -> int:
    """Number of scalar parameters in the model."""
    return int(sum(p.numel() for p in model.parameters()))
