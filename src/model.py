"""
model.py — CarClassifier definition
ResNet50 backbone + custom two-layer classification head
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


class CarClassifier(nn.Module):
    """
    ResNet50 with a custom two-layer classification head.

    Architecture:
        ResNet50 backbone (ImageNet pre-trained)
        └─ Global Average Pool  →  2048-d vector
        └─ FC(2048 → 512) + BatchNorm + ReLU + Dropout(0.5)
        └─ FC(512 → num_classes)
    """

    def __init__(self, num_classes: int = 196, dropout: float = 0.5):
        super().__init__()
        self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features  # 2048

        # Replace the original FC layer with a custom head
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    # ── Layer access helpers ──────────────────────────────────────────────
    def _head_params(self):
        return self.backbone.fc.parameters()

    def _top_backbone_params(self):
        """Parameters of layer3 and layer4 (unfrozen in Phase 2)."""
        for layer in [self.backbone.layer3, self.backbone.layer4]:
            yield from layer.parameters()

    # ── Freeze / unfreeze ─────────────────────────────────────────────────
    def freeze_backbone(self):
        """Phase 1: freeze entire backbone, train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self):
        """Phase 2: additionally unfreeze layer3 and layer4."""
        for layer in [self.backbone.layer3, self.backbone.layer4]:
            for param in layer.parameters():
                param.requires_grad = True

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
