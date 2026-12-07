"""Signal filtering, channel canonicalization, and train-only normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos


def apply_ecg_filters(
    signal: np.ndarray,
    fs: float = 360.0,
    filter_cfg: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Filter a continuous multi-channel ECG recording before beat segmentation.

    Uses zero-phase second-order sections (SOS) Butterworth bandpass filtering
    (default 0.5-40.0 Hz, order 4) for numerical stability and minimal phase distortion.
    """
    cfg = filter_cfg or {}
    if not cfg.get("enabled", True):
        return signal.astype(np.float64, copy=True)

    lowcut = float(cfg.get("lowcut_hz", 0.5))
    highcut = float(cfg.get("highcut_hz", 40.0))
    order = int(cfg.get("order", 4))
    zero_phase = bool(cfg.get("zero_phase", True))

    nyq = 0.5 * fs
    if not (0.0 < lowcut < highcut < nyq):
        raise ValueError(
            f"Invalid bandpass bounds ({lowcut}, {highcut}) Hz for fs={fs} Hz."
        )

    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    if zero_phase:
        filtered = sosfiltfilt(sos, signal, axis=0)
    else:
        from scipy.signal import sosfilt
        filtered = sosfilt(sos, signal, axis=0)

    notch_cfg = cfg.get("notch", {}) or {}
    if notch_cfg.get("enabled", False):
        notch_freq = float(notch_cfg.get("freq_hz", 60.0))
        q_factor = float(notch_cfg.get("quality_factor", 30.0))
        if 0.0 < notch_freq < nyq:
            b, a = iirnotch(notch_freq, q_factor, fs=fs)
            notch_sos = tf2sos(b, a)
            filtered = sosfiltfilt(notch_sos, filtered, axis=0)

    if not np.all(np.isfinite(filtered)):
        raise ValueError("Non-finite values produced during ECG filtering.")
    return filtered


def apply_channel_policy(
    signal: np.ndarray,
    sig_names: Tuple[str, ...],
    policy: str = "preserve_raw",
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Order the two ECG channels according to the configured channel policy."""
    sig = signal[:, :2]
    names = tuple(sig_names[:2])

    if policy == "preserve_raw":
        return sig, names
    if policy == "canonical_mlii_first":
        if len(names) == 2 and names[1] == "MLII" and names[0] != "MLII":
            return sig[:, [1, 0]], (names[1], names[0])
        return sig, names
    raise ValueError(f"Unknown channel_policy: {policy!r}")


class ChannelNormalizer:
    """Global per-channel scaler fitted strictly on training partition ECG windows.

    Preserves relative beat-to-beat amplitude differences (unlike per-beat z-scoring)
    while standardizing lead scale across subjects.
    """

    def __init__(self, method: str = "zscore", clip_std: Optional[float] = None) -> None:
        if method not in ("zscore", "robust"):
            raise ValueError(f"Unsupported normalization method: {method!r}")
        self.method = method
        self.clip_std = clip_std
        self.center_: Optional[np.ndarray] = None  # shape (C,)
        self.scale_: Optional[np.ndarray] = None   # shape (C,)

    def fit(self, windows: np.ndarray) -> "ChannelNormalizer":
        """Fit channel statistics on training windows of shape (N, C, T)."""
        if windows.ndim != 3:
            raise ValueError(f"Expected (N, C, T) windows, got {windows.shape}")
        if windows.shape[0] == 0:
            raise ValueError("Cannot fit ChannelNormalizer on empty training array.")

        # Compute statistics across all training beats and timepoints per channel
        flat = windows.transpose(1, 0, 2).reshape(windows.shape[1], -1).astype(np.float64)
        if self.method == "zscore":
            center = np.mean(flat, axis=1)
            scale = np.std(flat, axis=1)
        else:
            center = np.median(flat, axis=1)
            q75 = np.percentile(flat, 75, axis=1)
            q25 = np.percentile(flat, 25, axis=1)
            scale = (q75 - q25) / 1.3489795

        scale = np.where(scale < 1e-8, 1.0, scale)
        self.center_ = center.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, windows: np.ndarray, copy: bool = True) -> np.ndarray:
        """Apply fitted channel normalization to windows of shape (N, C, T)."""
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("ChannelNormalizer must be fitted before transform().")
        if windows.ndim != 3 or windows.shape[1] != len(self.center_):
            raise ValueError(
                f"Expected shape (N, {len(self.center_)}, T), got {windows.shape}"
            )

        out = windows.astype(np.float32, copy=copy)
        center = self.center_[None, :, None]
        scale = self.scale_[None, :, None]
        out = (out - center) / scale
        if self.clip_std is not None:
            out = np.clip(out, -float(self.clip_std), float(self.clip_std))
        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite values detected after ChannelNormalizer.transform().")
        return out

    def fit_transform(self, windows: np.ndarray) -> np.ndarray:
        return self.fit(windows).transform(windows)

    def save(self, path: Path) -> None:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Cannot save unfitted ChannelNormalizer.")
        payload = {
            "method": self.method,
            "clip_std": self.clip_std,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ChannelNormalizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(method=payload["method"], clip_std=payload.get("clip_std"))
        obj.center_ = np.asarray(payload["center"], dtype=np.float32)
        obj.scale_ = np.asarray(payload["scale"], dtype=np.float32)
        return obj


def plot_filtering_comparison(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    fs: float,
    record_id: str,
    sig_names: Tuple[str, ...],
    output_path: Path,
    duration_sec: float = 8.0,
) -> Path:
    """Plot raw vs bandpass-filtered ECG waveforms to verify morphology preservation."""
    n_samp = int(min(duration_sec * fs, raw_signal.shape[0]))
    t = np.arange(n_samp) / fs

    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
    for ch in range(2):
        axes[ch].plot(t, raw_signal[:n_samp, ch], label="Raw ECG", alpha=0.65, linewidth=0.9, color="#7f8c8d")
        axes[ch].plot(t, filtered_signal[:n_samp, ch], label="Filtered (0.5-40 Hz SOS)", linewidth=1.1, color="#1f618d")
        lead = sig_names[ch] if ch < len(sig_names) else f"Ch{ch}"
        axes[ch].set_ylabel(f"{lead} (mV)")
        axes[ch].legend(loc="upper right", fontsize=8.5)
        axes[ch].grid(alpha=0.25)

    axes[0].set_title(f"Before vs After Zero-Phase Butterworth Filtering — Record {record_id}")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
