from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

class ResNet18Embedder(nn.Module):

    def __init__(self, embedding_dim: int, pretrained: bool, dropout):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        layers = []
        if dropout > 0: layers.append(nn.Dropout(p=dropout))
        layers.extend([
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        ])
        self.projection = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embeddings = self.projection(features)
        return embeddings
