"""Memory-efficient PyTorch Dataset with consistent multi-view ECG augmentations."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import ChannelNormalizer
from src.features.cwt import CWTNormalizer


def _shift_edge_1d(arr: np.ndarray, shift: int) -> np.ndarray:
    """Shift a (C, T) array along time axis using edge padding (no wrap-around)."""
    if shift == 0:
        return arr
    out = np.empty_like(arr)
    if shift > 0:
        out[:, :shift] = arr[:, :1]
        out[:, shift:] = arr[:, :-shift]
    else:
        s = -shift
        out[:, -s:] = arr[:, -1:]
        out[:, :-s] = arr[:, s:]
    return out


def _shift_edge_2d(arr: np.ndarray, shift: int) -> np.ndarray:
    """Shift a (C, S, T) scalogram along time axis using edge padding (no wrap-around)."""
    if shift == 0:
        return arr
    out = np.empty_like(arr)
    if shift > 0:
        out[:, :, :shift] = arr[:, :, :1]
        out[:, :, shift:] = arr[:, :, :-shift]
    else:
        s = -shift
        out[:, :, -s:] = arr[:, :, -1:]
        out[:, :, :-s] = arr[:, :, s:]
    return out


class MultiViewECGDataset(Dataset):
    """Memory-mapped multi-view dataset returning aligned (raw, cwt, handcrafted, label).

    Supports subsetting via `indices` without duplicating underlying arrays in RAM.
    Applies consistent, physiologically plausible augmentations only when `augment=True`.
    """

    def __init__(
        self,
        indices: np.ndarray,
        labels: np.ndarray,
        raw_windows: Optional[np.ndarray] = None,
        cwt_scalograms: Optional[np.ndarray] = None,
        handcrafted_features: Optional[np.ndarray] = None,
        raw_normalizer: Optional[ChannelNormalizer] = None,
        cwt_normalizer: Optional[CWTNormalizer] = None,
        include_per_beat_norm: bool = False,
        augment: bool = False,
        aug_cfg: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.raw_windows = raw_windows
        self.cwt_scalograms = cwt_scalograms
        self.handcrafted_features = handcrafted_features
        self.raw_normalizer = raw_normalizer
        self.cwt_normalizer = cwt_normalizer
        self.include_per_beat_norm = bool(include_per_beat_norm)
        self.augment = augment
        self.aug_cfg = aug_cfg or {}
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        idx = int(self.indices[item])
        label = int(self.labels[idx])

        do_aug = self.augment and (self.rng.random() < float(self.aug_cfg.get("prob", 0.5)))
        alpha = 1.0
        shift_raw = 0
        if do_aug:
            lo, hi = self.aug_cfg.get("amplitude_scale_range", [0.9, 1.1])
            alpha = float(self.rng.uniform(lo, hi))
            max_shift = int(self.aug_cfg.get("max_time_shift_samples", 6))
            if max_shift > 0:
                shift_raw = int(self.rng.integers(-max_shift, max_shift + 1))

        sample: Dict[str, torch.Tensor] = {
            "label": torch.tensor(label, dtype=torch.long),
            "sample_idx": torch.tensor(idx, dtype=torch.long),
        }

        if self.raw_windows is not None:
            raw = np.asarray(self.raw_windows[idx], dtype=np.float32).copy()  # (C, T)
            if self.raw_normalizer is not None:
                raw = self.raw_normalizer.transform(raw[None, ...], copy=False)[0]
            if do_aug:
                raw = raw * alpha
                raw = _shift_edge_1d(raw, shift_raw)
                noise_std = float(self.aug_cfg.get("gaussian_noise_std", 0.02))
                if noise_std > 0:
                    raw = raw + self.rng.normal(0.0, noise_std, size=raw.shape).astype(np.float32)
                offset_std = float(self.aug_cfg.get("baseline_offset_std", 0.0))
                if offset_std > 0:
                    dc_shift = self.rng.normal(0.0, offset_std, size=(raw.shape[0], 1)).astype(np.float32)
                    raw = raw + dc_shift
                drift_std = float(self.aug_cfg.get("baseline_drift_std", 0.0))
                if drift_std > 0:
                    t_grid = np.linspace(0.0, raw.shape[1] / 360.0, raw.shape[1], dtype=np.float32)
                    freq = float(self.rng.uniform(0.15, 0.45))
                    phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
                    amp = self.rng.normal(0.0, drift_std, size=(raw.shape[0], 1)).astype(np.float32)
                    raw = raw + amp * np.sin(2.0 * np.pi * freq * t_grid + phase)[None, :]
                emg_std = float(self.aug_cfg.get("emg_noise_std", 0.0))
                if emg_std > 0:
                    # High-frequency muscle-like jitter (first difference of white noise)
                    w = self.rng.normal(0.0, emg_std, size=(raw.shape[0], raw.shape[1] + 1)).astype(np.float32)
                    raw = raw + 0.707 * (w[:, 1:] - w[:, :-1])
            if self.include_per_beat_norm:
                beat_mean = raw.mean(axis=-1, keepdims=True)
                beat_std = np.maximum(raw.std(axis=-1, keepdims=True), 1e-4)
                beat_norm = (raw - beat_mean) / beat_std
                raw = np.concatenate([raw, beat_norm], axis=0)
            sample["raw"] = torch.from_numpy(raw)

        if self.cwt_scalograms is not None:
            cwt = np.asarray(self.cwt_scalograms[idx], dtype=np.float32).copy()  # (C, S, T_cwt)
            if do_aug:
                # Consistent amplitude scaling in linear magnitude space before log1p:
                # log1p(alpha * |W|) = log1p(alpha * expm1(log1p(|W|)))
                if abs(alpha - 1.0) > 1e-6:
                    cwt = np.log1p(np.maximum(0.0, alpha * np.expm1(cwt))).astype(np.float32)
                if shift_raw != 0 and self.raw_windows is not None:
                    ratio = cwt.shape[-1] / float(self.raw_windows.shape[-1])
                    shift_cwt = int(round(shift_raw * ratio))
                    cwt = _shift_edge_2d(cwt, shift_cwt)
            if self.cwt_normalizer is not None:
                cwt = self.cwt_normalizer.transform_sample(cwt)
            sample["cwt"] = torch.from_numpy(cwt)

        if self.handcrafted_features is not None:
            feat = np.asarray(self.handcrafted_features[idx], dtype=np.float32).copy()
            if do_aug:
                # Very mild regularization jitter on scaled physiological vector
                feat = feat + self.rng.normal(0.0, 0.01, size=feat.shape).astype(np.float32)
            sample["features"] = torch.from_numpy(feat)

        return sample
