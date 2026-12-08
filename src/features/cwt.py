"""Optimized Continuous Wavelet Transform (CWT) scalogram extraction and memmap caching."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from numpy.lib.format import open_memmap
from tqdm import tqdm


def compute_cwt_scales(
    wavelet: str = "cmor1.5-1.0",
    num_scales: int = 32,
    min_freq_hz: float = 1.0,
    max_freq_hz: float = 45.0,
    fs: float = 360.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute logarithmically spaced CWT scales corresponding to target ECG frequencies."""
    freqs_hz = np.geomspace(max_freq_hz, min_freq_hz, num=num_scales)
    norm_freqs = freqs_hz / fs
    scales = pywt.frequency2scale(wavelet, norm_freqs)
    return scales.astype(np.float64), freqs_hz.astype(np.float64)


def estimate_cwt_storage_gb(
    num_beats: int,
    channels: int = 2,
    num_scales: int = 32,
    target_time_bins: int = 126,
    dtype: str = "float16",
) -> float:
    """Estimate disk and array footprint (in GB) before generating CWT scalograms."""
    bytes_per_elem = np.dtype(dtype).itemsize
    total_bytes = num_beats * channels * num_scales * target_time_bins * bytes_per_elem
    return total_bytes / (1024**3)


def _downsample_time_axis(scalogram: np.ndarray, target_time_bins: int) -> np.ndarray:
    """Block-average CWT magnitude along the time axis for compact storage."""
    # scalogram shape: (..., S, T)
    orig_t = scalogram.shape[-1]
    if target_time_bins == orig_t:
        return scalogram
    if orig_t % target_time_bins == 0:
        factor = orig_t // target_time_bins
        new_shape = scalogram.shape[:-1] + (target_time_bins, factor)
        return scalogram.reshape(new_shape).mean(axis=-1)
    # Fallback linear interpolation over time bins
    indices = np.linspace(0, orig_t - 1, num=target_time_bins)
    idx_low = np.floor(indices).astype(int)
    idx_high = np.minimum(idx_low + 1, orig_t - 1)
    alpha = (indices - idx_low).astype(scalogram.dtype)
    return (1.0 - alpha) * scalogram[..., idx_low] + alpha * scalogram[..., idx_high]


def compute_cwt_for_batch(
    windows: np.ndarray,
    scales: np.ndarray,
    wavelet: str = "cmor1.5-1.0",
    fs: float = 360.0,
    target_time_bins: int = 126,
    use_log_magnitude: bool = True,
    out_dtype: str = "float16",
) -> np.ndarray:
    """Compute CWT scalograms for a batch of ECG windows of shape (B, C, T).

    PyWavelets supports vectorized 1D CWT along axis=-1, making chunked batch
    computation fast without spawning heavy per-beat processes.
    Returns shape (B, C, num_scales, target_time_bins).
    """
    if windows.ndim != 3:
        raise ValueError(f"Expected (B, C, T) windows, got {windows.shape}")

    # pywt.cwt with method='fft' matches 'conv' to ~2e-5 while running >2x faster
    coeffs, _ = pywt.cwt(
        windows.astype(np.float32, copy=False),
        scales,
        wavelet,
        sampling_period=1.0 / fs,
        method="fft",
        axis=-1,
    )
    mag = np.abs(coeffs).astype(np.float32)  # (S, B, C, T)
    mag = np.transpose(mag, (1, 2, 0, 3))    # (B, C, S, T)

    if target_time_bins != mag.shape[-1]:
        mag = _downsample_time_axis(mag, target_time_bins=target_time_bins)

    if use_log_magnitude:
        mag = np.log1p(mag)

    if not np.all(np.isfinite(mag)):
        raise ValueError("Non-finite values produced during CWT computation.")

    return mag.astype(out_dtype)


def _cwt_worker_task(args: Tuple[int, int, np.ndarray, np.ndarray, str, float, int, bool, str]) -> Tuple[int, int, np.ndarray]:
    """Top-level picklable worker function for parallel CWT chunk computation."""
    s, e, batch_win, scales, wavelet, fs, target_time_bins, use_log_mag, out_dtype = args
    out = compute_cwt_for_batch(
        windows=batch_win,
        scales=scales,
        wavelet=wavelet,
        fs=fs,
        target_time_bins=target_time_bins,
        use_log_magnitude=use_log_mag,
        out_dtype=out_dtype,
    )
    return s, e, out


def generate_or_load_cwt_memmap(
    windows: np.ndarray,
    cache_dir: Path,
    config: Dict[str, Any],
    task_mode: str = "5class",
    force_recompute: bool = False,
) -> Tuple[np.ndarray, Path, np.ndarray]:
    """Generate (with restartable chunk checkpoints) or memory-map cached CWT scalograms."""
    cwt_cfg = config.get("features", {}).get("cwt", {})
    fs = float(config.get("dataset", {}).get("expected_fs", 360.0))
    wavelet = str(cwt_cfg.get("wavelet", "cmor1.5-1.0"))
    num_scales = int(cwt_cfg.get("num_scales", 32))
    min_freq_hz = float(cwt_cfg.get("min_freq_hz", 1.0))
    max_freq_hz = float(cwt_cfg.get("max_freq_hz", 45.0))
    target_time_bins = int(cwt_cfg.get("target_time_bins", 126))
    use_log_mag = bool(cwt_cfg.get("use_log_magnitude", True))
    out_dtype = str(cwt_cfg.get("dtype", "float16"))
    chunk_size = int(cwt_cfg.get("chunk_size", 2048))
    req_workers = int(cwt_cfg.get("num_workers", 4))
    num_workers = min(max(1, req_workers), max(1, (os.cpu_count() or 1) - 1))

    scales, freqs_hz = compute_cwt_scales(
        wavelet=wavelet,
        num_scales=num_scales,
        min_freq_hz=min_freq_hz,
        max_freq_hz=max_freq_hz,
        fs=fs,
    )

    n_beats, n_ch, _ = windows.shape
    est_gb = estimate_cwt_storage_gb(
        num_beats=n_beats,
        channels=n_ch,
        num_scales=num_scales,
        target_time_bins=target_time_bins,
        dtype=out_dtype,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_wavelet = wavelet.replace(".", "_")
    filter_cfg = config.get("preprocessing", {}).get("filter", {})
    bp_high = str(filter_cfg.get("highcut_hz", 55.0)).replace(".", "p")
    med_tag = "med" if (filter_cfg.get("median_baseline") or {}).get("enabled", False) else ""
    wav_tag = "wden" if (filter_cfg.get("wavelet_denoise") or {}).get("enabled", False) else ""
    fmax_tag = str(max_freq_hz).replace(".", "p")
    cache_stem = f"cwt_{task_mode}_{safe_wavelet}_{num_scales}x{target_time_bins}_bp{bp_high}{med_tag}{wav_tag}_f{fmax_tag}"
    mmap_path = cache_dir / f"{cache_stem}_{out_dtype}.npy"
    progress_path = cache_dir / f"{cache_stem}.progress.json"

    expected_shape = (n_beats, n_ch, num_scales, target_time_bins)

    # Check if already completed
    if (
        not force_recompute
        and mmap_path.is_file()
        and progress_path.is_file()
    ):
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        if prog.get("completed", False) and tuple(prog.get("shape", [])) == expected_shape:
            arr = np.load(mmap_path, mmap_mode="r")
            if arr.shape == expected_shape:
                print(f"[CWT] Loaded cached memory-mapped scalograms: {mmap_path} ({est_gb:.2f} GB)")
                return arr, mmap_path, freqs_hz

    print(
        f"[CWT] Computing scalograms for {n_beats:,} beats -> shape {expected_shape}, "
        f"dtype={out_dtype}, estimated disk={est_gb:.2f} GB"
    )

    start_idx = 0
    if not force_recompute and mmap_path.is_file() and progress_path.is_file():
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        if tuple(prog.get("shape", [])) == expected_shape:
            start_idx = int(prog.get("next_idx", 0))
            mmap_arr = open_memmap(mmap_path, mode="r+")
            print(f"[CWT] Resuming from beat index {start_idx:,}/{n_beats:,}")
        else:
            mmap_arr = open_memmap(mmap_path, mode="w+", dtype=np.dtype(out_dtype), shape=expected_shape)
    else:
        mmap_arr = open_memmap(mmap_path, mode="w+", dtype=np.dtype(out_dtype), shape=expected_shape)

    chunk_ranges = [(s, min(s + chunk_size, n_beats)) for s in range(start_idx, n_beats, chunk_size)]
    if chunk_ranges:
        if num_workers > 1 and len(chunk_ranges) > 1:
            # Process in bounded waves so RAM stays small while saturating CPU cores
            wave_size = num_workers
            pbar = tqdm(total=len(chunk_ranges), desc=f"CWT Scalograms ({num_workers}w)", unit="chunk")
            for w_start in range(0, len(chunk_ranges), wave_size):
                wave = chunk_ranges[w_start : w_start + wave_size]
                tasks = [
                    (
                        s, e,
                        np.asarray(windows[s:e], dtype=np.float32),
                        scales, wavelet, fs, target_time_bins, use_log_mag, out_dtype,
                    )
                    for s, e in wave
                ]
                with ProcessPoolExecutor(max_workers=min(num_workers, len(wave))) as pool:
                    futures = [pool.submit(_cwt_worker_task, t) for t in tasks]
                    wave_end = max(e for _, e in wave)
                    for fut in as_completed(futures):
                        s, e, cwt_batch = fut.result()
                        mmap_arr[s:e] = cwt_batch
                        pbar.update(1)
                mmap_arr.flush()
                progress_path.write_text(
                    json.dumps(
                        {"shape": list(expected_shape), "next_idx": wave_end, "completed": wave_end >= n_beats}
                    ),
                    encoding="utf-8",
                )
            pbar.close()
        else:
            for s, e in tqdm(chunk_ranges, desc="CWT Scalograms", unit="chunk"):
                batch_win = np.asarray(windows[s:e], dtype=np.float32)
                cwt_batch = compute_cwt_for_batch(
                    windows=batch_win,
                    scales=scales,
                    wavelet=wavelet,
                    fs=fs,
                    target_time_bins=target_time_bins,
                    use_log_magnitude=use_log_mag,
                    out_dtype=out_dtype,
                )
                mmap_arr[s:e] = cwt_batch
                mmap_arr.flush()
                progress_path.write_text(
                    json.dumps(
                        {
                            "shape": list(expected_shape),
                            "next_idx": e,
                            "completed": e >= n_beats,
                        }
                    ),
                    encoding="utf-8",
                )

    del mmap_arr
    arr_ro = np.load(mmap_path, mmap_mode="r")
    return arr_ro, mmap_path, freqs_hz


class CWTNormalizer:
    """Per-channel CWT scalogram normalizer fitted strictly on training split indices."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None  # shape (C,)
        self.std_: Optional[np.ndarray] = None   # shape (C,)

    def fit(self, cwt_mmap: np.ndarray, train_idx: np.ndarray, chunk_size: int = 4096) -> "CWTNormalizer":
        """Compute streaming mean and std over training indices without loading full array into RAM."""
        n_ch = cwt_mmap.shape[1]
        sum_c = np.zeros(n_ch, dtype=np.float64)
        sum_sq_c = np.zeros(n_ch, dtype=np.float64)
        count_c = 0

        sorted_idx = np.sort(train_idx)
        for s in range(0, len(sorted_idx), chunk_size):
            batch_idx = sorted_idx[s : s + chunk_size]
            chunk = np.asarray(cwt_mmap[batch_idx], dtype=np.float64)  # (B, C, S, T)
            flat = chunk.transpose(1, 0, 2, 3).reshape(n_ch, -1)
            sum_c += flat.sum(axis=1)
            sum_sq_c += np.square(flat).sum(axis=1)
            count_c += flat.shape[1]

        mean = sum_c / max(1, count_c)
        var = np.maximum(0.0, (sum_sq_c / max(1, count_c)) - np.square(mean))
        std = np.sqrt(var)
        std = np.where(std < 1e-6, 1.0, std)

        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        return self

    def transform_sample(self, cwt_sample: np.ndarray) -> np.ndarray:
        """Normalize a single (C, S, T) or batch (B, C, S, T) CWT tensor."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("CWTNormalizer must be fitted before transform_sample().")
        x = cwt_sample.astype(np.float32, copy=False)
        if x.ndim == 3:
            return (x - self.mean_[:, None, None]) / self.std_[:, None, None]
        if x.ndim == 4:
            return (x - self.mean_[None, :, None, None]) / self.std_[None, :, None, None]
        raise ValueError(f"Expected 3D or 4D CWT tensor, got shape {x.shape}")

    def save(self, path: Path) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot save unfitted CWTNormalizer.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"mean": self.mean_.tolist(), "std": self.std_.tolist()}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CWTNormalizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls()
        obj.mean_ = np.asarray(data["mean"], dtype=np.float32)
        obj.std_ = np.asarray(data["std"], dtype=np.float32)
        return obj


def plot_cwt_scalograms_by_class(
    cwt_mmap: np.ndarray,
    metadata: pd.DataFrame,
    freqs_hz: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> Path:
    """Visualize representative CWT scalograms (Lead 0 & Lead 1) for every AAMI class."""
    present = [c for c in class_names if (metadata["aami_class"] == c).any()]
    fig, axes = plt.subplots(len(present), 2, figsize=(10.5, 2.4 * len(present)), sharex=True, sharey=True)
    if len(present) == 1:
        axes = np.expand_dims(axes, axis=0)

    n_scales, n_tbins = cwt_mmap.shape[2], cwt_mmap.shape[3]
    t_axis = np.linspace(-0.25, 0.45, n_tbins)

    for r_idx, cls in enumerate(present):
        sub = metadata[metadata["aami_class"] == cls]
        row = sub.iloc[0]
        uid = int(row["sample_uid"]) if "sample_uid" in sub.columns else int(sub.index[0])
        scalo = np.asarray(cwt_mmap[uid], dtype=np.float32)
        for ch in range(2):
            ax = axes[r_idx, ch]
            im = ax.imshow(
                scalo[ch],
                aspect="auto",
                origin="upper",
                extent=[t_axis[0], t_axis[-1], freqs_hz[-1], freqs_hz[0]],
                cmap="magma",
            )
            ax.axvline(0.0, color="cyan", linestyle=":", linewidth=0.8)
            if ch == 0:
                ax.set_ylabel(f"Class {cls}\n(rec {row['record_id']})\nFreq (Hz)", fontsize=8.5)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    axes[0, 0].set_title("CWT Scalogram — Channel 0 (log1p |W|)")
    axes[0, 1].set_title("CWT Scalogram — Channel 1 (log1p |W|)")
    axes[-1, 0].set_xlabel("Time relative to R-peak (s)")
    axes[-1, 1].set_xlabel("Time relative to R-peak (s)")
    fig.suptitle("Representative CWT Time-Frequency Scalograms by AAMI Class", y=1.01, fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
