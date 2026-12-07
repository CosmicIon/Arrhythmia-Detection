"""Weighted random sampling for imbalanced training batches (train split only)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def build_weighted_sampler(
    train_labels: np.ndarray,
    num_classes: int,
    power: float = 0.5,
) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler with partial inverse-frequency balancing.

    `power=0.5` yields square-root inverse weighting (gentler than full 1.0 uniform
    sampling to avoid extreme repetition of very rare classes).
    Must ONLY be used on the training DataLoader, never validation or test.
    """
    labels = np.asarray(train_labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / np.power(counts, float(power))
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )
