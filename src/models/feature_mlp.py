"""MLP encoder for handcrafted physiological and ECG morphological features."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class PhysiologicalFeatureMLP(nn.Module):
    """Residual MLP encoding handcrafted RR and morphological features to 64 dimensions."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int] = (128, 96),
        embedding_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        layers = [nn.LayerNorm(in_features)]
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim

        layers.extend(
            [
                nn.Linear(prev_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureMLPClassifier(nn.Module):
    """Standalone MLP classifier for physiological features (Experiment E4)."""

    def __init__(self, backbone: PhysiologicalFeatureMLP, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embedding_dim, num_classes)

    def forward(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = batch["features"] if isinstance(batch, dict) else batch
        emb = self.backbone(x)
        return self.head(emb)
