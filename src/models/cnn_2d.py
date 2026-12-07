"""Compact 2D ResNet architecture for multi-channel ECG CWT scalograms."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock2D(nn.Module):
    """2D residual block tailored for time-frequency ECG scalograms."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class CWTResNet2D(nn.Module):
    """Time-frequency 2D CNN encoder returning a 128-dim embedding (no ImageNet assumptions)."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 24,
        embedding_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
        )
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 5

        self.stage1 = ResidualBlock2D(c1, c1, stride=1, dropout=dropout * 0.4)
        self.stage2 = ResidualBlock2D(c1, c2, stride=(2, 2), dropout=dropout * 0.5)
        self.stage3 = ResidualBlock2D(c2, c3, stride=(2, 2), dropout=dropout * 0.6)
        self.stage4 = ResidualBlock2D(c3, c4, stride=(2, 2), dropout=dropout * 0.7)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(c4 * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        avg = self.avg_pool(h).flatten(1)
        mx = self.max_pool(h).flatten(1)
        return self.proj(torch.cat([avg, mx], dim=1))


class CWT2DClassifier(nn.Module):
    """Standalone 2D CNN classifier on CWT scalograms (Experiment E3)."""

    def __init__(self, backbone: CWTResNet2D, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embedding_dim, num_classes)

    def forward(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = batch["cwt"] if isinstance(batch, dict) else batch
        emb = self.backbone(x)
        return self.head(emb)
