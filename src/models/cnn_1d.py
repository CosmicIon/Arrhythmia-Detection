"""1D ResNet + Squeeze-and-Excitation backbone for time-domain ECG heartbeat windows."""

from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock1D(nn.Module):
    """Channel attention for multi-lead 1D ECG feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1)
        return x * scale


class ResidualBlock1D(nn.Module):
    """1D residual block with BatchNorm, GELU, Dropout, and optional SE attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.2,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class ECGResNet1D(nn.Module):
    """Time-domain ECG encoder returning a fixed-dimensional feature embedding (default 128)."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        embedding_dim: int = 128,
        dropout: float = 0.3,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 3
        c4 = base_channels * 4

        self.stage1 = ResidualBlock1D(c1, c1, kernel_size=5, stride=1, dropout=dropout * 0.5, use_se=use_se)
        self.stage2 = ResidualBlock1D(c1, c2, kernel_size=5, stride=2, dropout=dropout * 0.5, use_se=use_se)
        self.stage3 = ResidualBlock1D(c2, c3, kernel_size=3, stride=2, dropout=dropout * 0.7, use_se=use_se)
        self.stage4 = ResidualBlock1D(c3, c4, kernel_size=3, stride=2, dropout=dropout * 0.7, use_se=use_se)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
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
        pooled = torch.cat([self.avg_pool(h).squeeze(-1), self.max_pool(h).squeeze(-1)], dim=1)
        return self.proj(pooled)


class ECG1DClassifier(nn.Module):
    """Standalone 1D CNN classifier (Experiment E2)."""

    def __init__(self, backbone: ECGResNet1D, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embedding_dim, num_classes)

    def forward(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = batch["raw"] if isinstance(batch, dict) else batch
        emb = self.backbone(x)
        return self.head(emb)
