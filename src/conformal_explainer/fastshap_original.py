"""Models matching the original TensorFlow FastSHAP image recipe."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class TruncatedResNet50Explainer(nn.Module):
    """ResNet50 truncated at conv4_block3_2_conv with a 1x1 class head.

    This is the PyTorch equivalent of the architecture in the authors'
    TensorFlow CIFAR/Imagenette image experiments.  For 224px inputs it emits
    one 14x14 attribution grid per class.
    """

    def __init__(
        self,
        num_classes: int,
        imagenet_init: bool = True,
        imagenet_version: str = "v2",
    ):
        super().__init__()
        if imagenet_init:
            if imagenet_version not in {"v1", "v2"}:
                raise ValueError("imagenet_version must be 'v1' or 'v2'")
            weights = (
                models.ResNet50_Weights.IMAGENET1K_V1
                if imagenet_version == "v1"
                else models.ResNet50_Weights.IMAGENET1K_V2
            )
        else:
            weights = None
        base = models.resnet50(weights=weights)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3_block1 = base.layer3[0]
        self.layer3_block2 = base.layer3[1]
        block3 = base.layer3[2]
        self.block3_conv1 = block3.conv1
        self.block3_bn1 = block3.bn1
        self.block3_conv2 = block3.conv2
        self.head = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3_block1(x)
        x = self.layer3_block2(x)
        x = self.relu(self.block3_bn1(self.block3_conv1(x)))
        x = self.block3_conv2(x)
        return self.head(x)


def make_original_surrogate(num_classes: int) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def logit_link(probabilities: torch.Tensor) -> torch.Tensor:
    probabilities = probabilities.clamp(1e-7, 1 - 1e-7)
    return torch.log(probabilities / (1 - probabilities))
