"""
Step 5: EfficientNet-B0 with a 7-class classifier head.

Transfer learning strategy:
  1. Load ImageNet-pretrained EfficientNet-B0
  2. Replace the final layer (1000 -> 7 outputs)
  3. Freeze the feature extractor (train only the classifier)
  4. Later: unfreeze the last few feature blocks and fine-tune

Quick self-test:  python src/model.py
"""

import torch
import torch.nn as nn
from torchvision import models

from utils import count_parameters


def create_model(num_classes: int = 7, pretrained: bool = True, dropout: float = 0.2):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_features(model):
    """Freeze the whole feature extractor; the classifier stays trainable."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model, n_blocks: int = 3):
    """Unfreeze the last n_blocks of model.features (EfficientNet-B0 has 9)."""
    for block in model.features[-n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True


if __name__ == "__main__":
    model = create_model()
    freeze_features(model)
    total, trainable = count_parameters(model)
    print(f"Frozen backbone -> total: {total:,} | trainable: {trainable:,}")
    unfreeze_last_blocks(model, 3)
    total, trainable = count_parameters(model)
    print(f"After unfreezing last 3 blocks -> trainable: {trainable:,}")
    out = model(torch.randn(2, 3, 224, 224))
    print("Output shape:", tuple(out.shape), "(expected (2, 7))")
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
