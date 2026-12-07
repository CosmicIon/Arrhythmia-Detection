"""Handcrafted physiological (RR-interval) and ECG morphological feature extraction.

Feature Documentation:
- RR Interval Features (from beat positions on the continuous recording):
  * `prev_rr_sec`: Time elapsed since the immediately preceding heartbeat annotation.
  * `local_mean_rr_sec`: Causal rolling mean of up to `local_rr_window` prior RR intervals
    within the same recording (captures local baseline heart rate).
  * `local_rr_std_sec`: Causal rolling standard deviation of prior RR intervals (distinguishes
    irregular rhythms like AFib from isolated premature beats).
  * `local_rr_rmssd_sec`: Causal rolling RMSSD of consecutive prior RR differences.
  * `prev_rr_ratio`: `prev_rr_sec / local_mean_rr_sec` (< 1 indicates premature beat).
  * `prev_rr_zscore`: `(prev_rr_sec - local_mean_rr_sec) / (local_rr_std_sec + 0.05)` (clipped).
  * `inst_hr_bpm`: `60.0 / clip(prev_rr_sec, 0.2, 3.0)`.
  * Offline-only future-beat features (omitted when `causal_only=True`):
    - `next_rr_sec`: Time to the immediately following heartbeat annotation.
    - `next_rr_ratio`: `next_rr_sec / local_mean_rr_sec` (> 1 indicates compensatory pause).
    - `rr_diff_sec`: `next_rr_sec - prev_rr_sec`.

- Morphological Features (computed per ECG channel ch0, ch1 on segmented beat window):
  * `r_amp`: Signal amplitude at the annotation sample index (`pre_samples`).
  * `min_amp`, `max_amp`, `ptp_amp`: Minimum, maximum, and peak-to-peak amplitude.
  * `mean_amp`, `std_amp`, `rms_energy`: Window mean, standard deviation, and RMS amplitude.
  * `qrs_energy_ratio`: Energy within ±15 samples (±42 ms @ 360 Hz) around R-peak / total energy.
  * `pre_r_energy_ratio`: Energy prior to R-42ms (P/PR region) / total energy.
  * `post_r_energy_ratio`: Energy after R+42ms (ST/T region) / total energy.
  * `skewness`, `excess_kurtosis`: Higher-order amplitude shape statistics.
  * `est_qrs_width_ms`: Heuristic width around R-peak where |x - median| >= 0.25 * max(|x_qrs|).
    NOTE: This is an amplitude-threshold heuristic, not a clinical fiducial Q/S onset/offset.
  * `zero_crossing_rate`: Mean-centered sign-change rate across the beat window.

- Cross-lead features:
  * `lead_pearson_corr`: Pearson correlation between channel 0 and channel 1 in the beat window.
  * `lead_energy_log_ratio`: `log((energy_ch0 + eps) / (energy_ch1 + eps))`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

EPS = 1e-6


def get_handcrafted_feature_names(causal_only: bool = False) -> List[str]:
    """Return ordered list of handcrafted feature column names."""
    rr_names = [
        "prev_rr_sec",
        "local_mean_rr_sec",
        "local_rr_std_sec",
        "local_rr_rmssd_sec",
        "prev_rr_ratio",
        "prev_rr_zscore",
        "inst_hr_bpm",
    ]
    if not causal_only:
        rr_names.extend(["next_rr_sec", "next_rr_ratio", "rr_diff_sec"])

    per_ch_names = [
        "r_amp",
        "min_amp",
        "max_amp",
        "ptp_amp",
        "mean_amp",
        "std_amp",
        "rms_energy",
        "qrs_energy_ratio",
        "pre_r_energy_ratio",
        "post_r_energy_ratio",
        "skewness",
        "excess_kurtosis",
        "est_qrs_width_ms",
        "zero_crossing_rate",
    ]
    morph_names = [f"ch{ch}_{name}" for ch in (0, 1) for name in per_ch_names]
    cross_names = ["lead_pearson_corr", "lead_energy_log_ratio"]
    return rr_names + morph_names + cross_names


def _compute_local_causal_rr_stats(
    metadata: pd.DataFrame,
    window_beats: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal rolling RR mean, std, and RMSSD strictly within each recording."""
    n = len(metadata)
    local_mean = np.zeros(n, dtype=np.float32)
    local_std = np.zeros(n, dtype=np.float32)
    local_rmssd = np.zeros(n, dtype=np.float32)

    for _, grp in metadata.groupby("record_id", sort=False):
        idxs = grp.index.to_numpy()
        rr = np.clip(grp["prev_rr_sec"].to_numpy(dtype=np.float64), 0.15, 5.0)
        s = pd.Series(rr)
        m = s.rolling(window=window_beats, min_periods=1).mean().to_numpy()
        sd = s.rolling(window=window_beats, min_periods=2).std(ddof=0).fillna(0.0).to_numpy()
        diff_sq = pd.Series(np.diff(rr, prepend=rr[0]) ** 2)
        rmssd = np.sqrt(diff_sq.rolling(window=window_beats, min_periods=1).mean().to_numpy())

        local_mean[idxs] = np.maximum(m, 0.1).astype(np.float32)
        local_std[idxs] = np.clip(sd, 0.0, 2.0).astype(np.float32)
        local_rmssd[idxs] = np.clip(rmssd, 0.0, 2.0).astype(np.float32)
    return local_mean, local_std, local_rmssd


def extract_handcrafted_features(
    windows: np.ndarray,
    metadata: pd.DataFrame,
    pre_samples: int = 90,
    fs: float = 360.0,
    causal_only: bool = False,
    local_rr_window: int = 10,
    chunk_size: int = 8192,
) -> Tuple[np.ndarray, List[str]]:
    """Extract physiological RR and ECG morphological features for all segmented beats."""
    if len(windows) != len(metadata):
        raise ValueError(
            f"Windows ({len(windows)}) and metadata ({len(metadata)}) length mismatch."
        )

    feat_names = get_handcrafted_feature_names(causal_only=causal_only)
    n_beats, n_ch, win_len = windows.shape
    if n_ch != 2:
        raise ValueError(f"Expected 2 ECG channels, got {n_ch}")

    meta_reset = metadata.reset_index(drop=True)
    prev_rr = np.clip(meta_reset["prev_rr_sec"].to_numpy(dtype=np.float32), 0.15, 5.0)
    next_rr = np.clip(meta_reset["next_rr_sec"].to_numpy(dtype=np.float32), 0.15, 5.0)
    local_mean_rr, local_rr_std, local_rr_rmssd = _compute_local_causal_rr_stats(
        meta_reset, window_beats=local_rr_window
    )
    prev_rr_ratio = prev_rr / (local_mean_rr + EPS)
    prev_rr_zscore = np.clip((prev_rr - local_mean_rr) / (local_rr_std + 0.05), -10.0, 10.0)
    inst_hr_bpm = 60.0 / np.clip(prev_rr, 0.2, 3.0)

    rr_cols = [
        prev_rr,
        local_mean_rr,
        local_rr_std,
        local_rr_rmssd,
        prev_rr_ratio,
        prev_rr_zscore,
        inst_hr_bpm,
    ]
    if not causal_only:
        next_rr_ratio = next_rr / (local_mean_rr + EPS)
        rr_diff = next_rr - prev_rr
        rr_cols.extend([next_rr, next_rr_ratio, rr_diff])
    rr_mat = np.stack(rr_cols, axis=1).astype(np.float32)

    qrs_half = max(1, int(round(0.042 * fs)))  # ~15 samples = 42 ms
    qrs_start = max(0, pre_samples - qrs_half)
    qrs_end = min(win_len, pre_samples + qrs_half)

    # Heuristic QRS width search window (±70 ms around R-peak)
    w_half = max(1, int(round(0.070 * fs)))
    w_start = max(0, pre_samples - w_half)
    w_end = min(win_len, pre_samples + w_half)

    morph_list: List[np.ndarray] = []
    cross_list: List[np.ndarray] = []

    for s in range(0, n_beats, chunk_size):
        e = min(s + chunk_size, n_beats)
        x = np.asarray(windows[s:e], dtype=np.float32)  # (B, 2, T)

        ch_feats = []
        ch_energies = []
        for ch in (0, 1):
            xc = x[:, ch, :]  # (B, T)
            r_amp = xc[:, pre_samples]
            min_amp = xc.min(axis=1)
            max_amp = xc.max(axis=1)
            ptp_amp = max_amp - min_amp
            mean_amp = xc.mean(axis=1)
            std_amp = xc.std(axis=1)
            sq = np.square(xc)
            total_energy = sq.sum(axis=1) + EPS
            rms_energy = np.sqrt(sq.mean(axis=1))
            ch_energies.append(total_energy)

            qrs_e = sq[:, qrs_start:qrs_end].sum(axis=1) / total_energy
            pre_e = sq[:, :qrs_start].sum(axis=1) / total_energy
            post_e = sq[:, qrs_end:].sum(axis=1) / total_energy

            centered = xc - mean_amp[:, None]
            denom_std = np.maximum(std_amp, 1e-4)
            z = centered / denom_std[:, None]
            skewness = np.clip(np.mean(z**3, axis=1), -20.0, 20.0)
            excess_kurt = np.clip(np.mean(z**4, axis=1) - 3.0, -20.0, 50.0)

            # Heuristic QRS width around R-peak
            med = np.median(xc, axis=1, keepdims=True)
            qrs_slice = np.abs(xc[:, w_start:w_end] - med)
            peak_mag = np.maximum(qrs_slice.max(axis=1, keepdims=True), 1e-5)
            above_thresh = (qrs_slice >= 0.25 * peak_mag).sum(axis=1).astype(np.float32)
            est_qrs_ms = above_thresh * (1000.0 / fs)

            # Mean-centered zero-crossing rate
            signs = np.signbit(centered)
            zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float32)

            ch_feats.extend(
                [
                    r_amp,
                    min_amp,
                    max_amp,
                    ptp_amp,
                    mean_amp,
                    std_amp,
                    rms_energy,
                    qrs_e,
                    pre_e,
                    post_e,
                    skewness,
                    excess_kurt,
                    est_qrs_ms,
                    zcr,
                ]
            )

        morph_list.append(np.stack(ch_feats, axis=1).astype(np.float32))

        # Cross-lead correlation & log energy ratio
        x0 = x[:, 0, :] - x[:, 0, :].mean(axis=1, keepdims=True)
        x1 = x[:, 1, :] - x[:, 1, :].mean(axis=1, keepdims=True)
        num = (x0 * x1).sum(axis=1)
        den = np.sqrt(np.square(x0).sum(axis=1) * np.square(x1).sum(axis=1)) + 1e-6
        corr = np.clip(num / den, -1.0, 1.0)
        e_ratio = np.log((ch_energies[0] + EPS) / (ch_energies[1] + EPS))
        cross_list.append(np.stack([corr, e_ratio], axis=1).astype(np.float32))

    morph_mat = np.concatenate(morph_list, axis=0)
    cross_mat = np.concatenate(cross_list, axis=0)
    features = np.concatenate([rr_mat, morph_mat, cross_mat], axis=1).astype(np.float32)

    assert features.shape == (n_beats, len(feat_names)), (
        f"Feature shape {features.shape} != expected {(n_beats, len(feat_names))}"
    )
    assert np.all(np.isfinite(features)), "NaN or Inf found in handcrafted features."
    return features, feat_names


class HandcraftedFeatureExtractor:
    """Wrapper holding feature scaling parameters fitted strictly on training data."""

    def __init__(self, method: str = "standard") -> None:
        if method not in ("standard", "robust"):
            raise ValueError(f"Unknown scaler method: {method!r}")
        self.method = method
        self.scaler = StandardScaler() if method == "standard" else RobustScaler()
        self.feature_names: List[str] = []
        self.fitted: bool = False

    def fit(self, X_train: np.ndarray, feature_names: List[str]) -> "HandcraftedFeatureExtractor":
        self.feature_names = list(feature_names)
        self.scaler.fit(X_train)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("HandcraftedFeatureExtractor must be fitted before transform().")
        out = self.scaler.transform(X).astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite values produced during handcrafted feature scaling.")
        return out

    def fit_transform(self, X_train: np.ndarray, feature_names: List[str]) -> np.ndarray:
        return self.fit(X_train, feature_names).transform(X_train)

    def save(self, path: Path) -> None:
        if not self.fitted:
            raise RuntimeError("Cannot save unfitted HandcraftedFeatureExtractor.")
        payload: Dict[str, Any] = {
            "method": self.method,
            "feature_names": self.feature_names,
        }
        if self.method == "standard":
            payload["mean"] = self.scaler.mean_.tolist()
            payload["scale"] = self.scaler.scale_.tolist()
        else:
            payload["center"] = self.scaler.center_.tolist()
            payload["scale"] = self.scaler.scale_.tolist()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HandcraftedFeatureExtractor":
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(method=payload["method"])
        obj.feature_names = payload["feature_names"]
        if obj.method == "standard":
            obj.scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
            obj.scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
            obj.scaler.var_ = np.square(obj.scaler.scale_)
            obj.scaler.n_features_in_ = len(obj.feature_names)
        else:
            obj.scaler.center_ = np.asarray(payload["center"], dtype=np.float64)
            obj.scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
            obj.scaler.n_features_in_ = len(obj.feature_names)
        obj.fitted = True
        return obj
