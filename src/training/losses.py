"""Class weights, focal loss, and effective-number loss functions (train-set only)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
    mode: str = "inverse_sqrt",
    max_weight: float = 10.0,
    beta: float = 0.9999,
) -> torch.Tensor:
    """Compute clipped class weights strictly from training-set class frequencies."""
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    if np.any(counts <= 0):
        # Guard against zero-count classes in synthetic or edge-case subsets
        safe_counts = np.maximum(counts, 1.0)
    else:
        safe_counts = counts

    total = safe_counts.sum()
    if mode == "inverse":
        raw_weights = total / (num_classes * safe_counts)
    elif mode == "inverse_sqrt":
        raw_weights = np.sqrt(total / (num_classes * safe_counts))
    elif mode == "effective_num":
        effective_num = 1.0 - np.power(beta, safe_counts)
        raw_weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    else:
        raise ValueError(f"Unknown class weight mode: {mode!r}")

    # Normalize so mean weight is 1.0, then clip extreme minority boosts
    norm_weights = raw_weights / np.mean(raw_weights)
    clipped = np.clip(norm_weights, a_min=0.1, a_max=float(max_weight))
    return torch.tensor(clipped, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss operating on raw logits with optional label smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", weight if weight is not None else None)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        # True-class probability uses unsmoothed cross-entropy
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.weight is not None:
            alpha_t = self.weight.to(logits.device)[targets]
            focal = alpha_t * focal
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


class LogitAdjustmentLoss(nn.Module):
    """Logit Adjustment loss (Menon et al., ICLR 2021) for long-tail classification.

    Shifts training logits by `tau * log(class_prior)` so rare classes receive
    larger margin separation without unstable early gradient scaling.
    """

    def __init__(
        self,
        train_priors: torch.Tensor,
        tau: float = 0.75,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        log_priors = torch.log(torch.clamp(train_priors.float(), min=1e-8))
        self.register_buffer("log_priors", log_priors)
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_priors.to(logits.device).unsqueeze(0)
        return F.cross_entropy(
            adjusted_logits, targets, label_smoothing=self.label_smoothing
        )


def build_loss_fn(
    train_labels: np.ndarray,
    num_classes: int,
    imbalance_cfg: Dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, Optional[torch.Tensor]]:
    """Build loss criterion and optional class weight tensor according to imbalance strategy."""
    strategy = str(imbalance_cfg.get("strategy", "logit_adjust")).lower()
    weight_mode = str(imbalance_cfg.get("weight_mode", "inverse_sqrt"))
    max_weight = float(imbalance_cfg.get("max_class_weight", 3.0))
    focal_gamma = float(imbalance_cfg.get("focal_gamma", 2.0))
    logit_adjust_tau = float(imbalance_cfg.get("logit_adjust_tau", 0.75))
    label_smoothing = float(imbalance_cfg.get("label_smoothing", 0.0))
    beta = float(imbalance_cfg.get("effective_num_beta", 0.9999))

    if strategy in ("none", "weighted_sampler"):
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing), None

    if strategy == "logit_adjust":
        counts = np.bincount(
            np.asarray(train_labels, dtype=np.int64), minlength=num_classes
        ).astype(np.float64)
        priors = torch.tensor(
            np.maximum(counts, 1.0) / max(1.0, counts.sum()), dtype=torch.float32
        )
        return (
            LogitAdjustmentLoss(
                train_priors=priors, tau=logit_adjust_tau, label_smoothing=label_smoothing
            ).to(device),
            None,
        )

    if strategy == "weighted_ce":
        w = compute_class_weights(
            train_labels, num_classes=num_classes, mode=weight_mode, max_weight=max_weight
        ).to(device)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing), w

    if strategy == "effective_num":
        w = compute_class_weights(
            train_labels,
            num_classes=num_classes,
            mode="effective_num",
            max_weight=max_weight,
            beta=beta,
        ).to(device)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing), w

    if strategy == "focal":
        return FocalLoss(
            gamma=focal_gamma, weight=None, label_smoothing=label_smoothing
        ).to(device), None

    if strategy == "combined":
        w = compute_class_weights(
            train_labels, num_classes=num_classes, mode="inverse_sqrt", max_weight=max_weight
        ).to(device)
        return FocalLoss(
            gamma=focal_gamma, weight=w, label_smoothing=label_smoothing
        ).to(device), w

    raise ValueError(
        f"Unknown imbalance strategy {strategy!r}. "
        "Choose from 'none', 'logit_adjust', 'weighted_ce', 'weighted_sampler', 'focal', 'effective_num', 'combined'."
    )
