"""Heartbeat window segmentation around expert annotations (with QRS hook for future extension).

NOTE: The primary experiments use expert-reviewed MIT-BIH beat annotations to center
each heartbeat window. This is an annotation-assisted heartbeat classification setup,
not autonomous QRS beat detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

from src.data.annotation_mapping import (
    get_label_to_index,
    map_symbol_to_aami,
)
from src.data.dataset_loader import (
    discover_record_ids,
    get_subject_id,
    load_record_signal_and_annotations,
    read_record_header,
)
from src.data.preprocessing import apply_channel_policy, apply_ecg_filters


class BeatLocator(Protocol):
    """Protocol enabling future pluggable automatic QRS detectors."""

    def locate_beats(self, signal: np.ndarray, fs: float) -> np.ndarray:
        """Return 1D integer array of R-peak sample indices."""
        ...


@dataclass
class SegmentationResult:
    """Segmented heartbeat array and aligned per-beat metadata DataFrame."""

    windows: np.ndarray        # shape (N, C, T), float32
    metadata: pd.DataFrame     # N rows, aligned 1-to-1 with windows
    excluded_boundary_beats: int
    excluded_paced_beats: int
    window_samples: int
    pre_samples: int
    post_samples: int


def compute_window_geometry(
    fs: float = 360.0,
    pre_sec: float = 0.25,
    post_sec: float = 0.45,
) -> Tuple[int, int, int]:
    """Convert pre/post seconds to exact integer sample counts (90 + 162 = 252 at 360 Hz)."""
    pre_samples = int(round(pre_sec * fs))
    post_samples = int(round(post_sec * fs))
    total_samples = pre_samples + post_samples
    if pre_samples <= 0 or post_samples <= 0:
        raise ValueError("pre_samples and post_samples must be positive.")
    return pre_samples, post_samples, total_samples


def segment_all_recordings(
    dataset_dir: Path,
    config: Dict[str, Any],
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> SegmentationResult:
    """Filter continuous recordings and extract fixed-length multi-channel heartbeat windows.

    Saves windows as float32 `.npy` (memory-mappable) and metadata as `.csv` when `cache_dir`
    is provided, avoiding redundant recomputation across notebooks/experiments.
    """
    ds_cfg = config.get("dataset", {})
    pre_cfg = config.get("preprocessing", {})
    seg_cfg = pre_cfg.get("segmentation", {})
    filter_cfg = pre_cfg.get("filter", {})

    task_mode = ds_cfg.get("task_mode", "5class")
    paced_records = set(ds_cfg.get("paced_records", ["102", "104", "107", "217"]))
    exclude_paced = bool(ds_cfg.get("exclude_paced_in_4class", True)) and task_mode == "4class"
    shared_groups = ds_cfg.get("shared_subject_groups", {"201": "201_202", "202": "201_202"})

    fs_expected = float(ds_cfg.get("expected_fs", 360.0))
    pre_sec = float(seg_cfg.get("pre_sec", 0.25))
    post_sec = float(seg_cfg.get("post_sec", 0.45))
    boundary_policy = seg_cfg.get("boundary_policy", "exclude")
    channel_policy = pre_cfg.get("channel_policy", "preserve_raw")

    if boundary_policy not in ("exclude", "edge_pad"):
        raise ValueError(
            f"Invalid boundary_policy {boundary_policy!r}. Must be 'exclude' or 'edge_pad' (never circular wrap)."
        )

    pre_samples, post_samples, total_samples = compute_window_geometry(
        fs=fs_expected, pre_sec=pre_sec, post_sec=post_sec
    )
    label_to_idx = get_label_to_index(task_mode)

    low_hz = str(filter_cfg.get("lowcut_hz", 0.5)).replace(".", "p")
    high_hz = str(filter_cfg.get("highcut_hz", 55.0)).replace(".", "p")
    med_tag = "med" if (filter_cfg.get("median_baseline") or {}).get("enabled", False) else ""
    notch_tag = "n60" if (filter_cfg.get("notch") or {}).get("enabled", False) else ""
    wav_tag = "wden" if (filter_cfg.get("wavelet_denoise") or {}).get("enabled", False) else ""
    bp_tag = f"bp{low_hz}_{high_hz}{med_tag}{notch_tag}{wav_tag}" if filter_cfg.get("enabled", True) else "raw"
    cache_win_path = cache_dir / f"raw_windows_{task_mode}_{total_samples}_{bp_tag}.npy" if cache_dir else None
    cache_meta_path = cache_dir / f"beat_metadata_{task_mode}_{total_samples}_{bp_tag}.csv" if cache_dir else None

    if (
        use_cache
        and cache_win_path is not None
        and cache_meta_path is not None
        and cache_win_path.is_file()
        and cache_meta_path.is_file()
    ):
        windows = np.load(cache_win_path, mmap_mode="r")
        metadata = pd.read_csv(
            cache_meta_path,
            dtype={"record_id": str, "subject_id": str, "orig_symbol": str, "aami_class": str},
        )
        if len(windows) == len(metadata) and windows.shape[1:] == (2, total_samples):
            return SegmentationResult(
                windows=np.asarray(windows, dtype=np.float32),
                metadata=metadata,
                excluded_boundary_beats=int(metadata.attrs.get("excluded_boundary_beats", 0)),
                excluded_paced_beats=0,
                window_samples=total_samples,
                pre_samples=pre_samples,
                post_samples=post_samples,
            )

    record_ids = discover_record_ids(dataset_dir)
    all_windows: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    excluded_boundary = 0
    excluded_paced = 0

    for rec_id in record_ids:
        if exclude_paced and rec_id in paced_records:
            # Track how many beats belonged to excluded paced records
            _, _, ann_tmp = load_record_signal_and_annotations(dataset_dir, rec_id)
            excluded_paced += sum(
                1 for s in ann_tmp.symbol if map_symbol_to_aami(str(s), "5class") is not None
            )
            continue

        meta = read_record_header(dataset_dir, rec_id, shared_groups)
        if abs(meta.fs - fs_expected) > 1e-6:
            raise ValueError(f"Record {rec_id} has fs={meta.fs}, expected {fs_expected}")

        signal, _, ann = load_record_signal_and_annotations(dataset_dir, rec_id)
        signal, lead_names = apply_channel_policy(signal, meta.sig_names, channel_policy)
        filtered = apply_ecg_filters(signal, fs=meta.fs, filter_cfg=filter_cfg)

        # Collect ALL valid AAMI-mappable heartbeat positions first for accurate RR timing,
        # while tracking MIT-BIH '~' signal-quality state transitions (subtype != 0 -> noisy)
        beat_positions: List[int] = []
        beat_symbols: List[str] = []
        beat_aami: List[str] = []
        beat_noisy: List[bool] = []
        subtypes = ann.subtype if ann.subtype is not None else np.zeros(len(ann.sample), dtype=int)
        current_noisy_state = False

        for samp_pos, sym, sub_val in zip(ann.sample, ann.symbol, subtypes):
            sym_str = str(sym)
            if sym_str == "~":
                current_noisy_state = int(sub_val) != 0
                continue
            aami = map_symbol_to_aami(sym_str, task_mode=task_mode)
            if aami is not None:
                beat_positions.append(int(samp_pos))
                beat_symbols.append(sym_str)
                beat_aami.append(aami)
                beat_noisy.append(current_noisy_state)

        if not beat_positions:
            continue

        pos_arr = np.asarray(beat_positions, dtype=np.int64)
        rr_sec = np.diff(pos_arr) / meta.fs
        median_rr = float(np.median(rr_sec)) if len(rr_sec) > 0 else 0.8

        sig_len = filtered.shape[0]
        subj_id = get_subject_id(rec_id, shared_groups)

        for b_idx, (samp_pos, sym_str, aami_cls, is_noisy) in enumerate(
            zip(beat_positions, beat_symbols, beat_aami, beat_noisy)
        ):
            start = samp_pos - pre_samples
            end = samp_pos + post_samples

            if start < 0 or end > sig_len:
                if boundary_policy == "exclude":
                    excluded_boundary += 1
                    continue
                # edge_pad (never circular wrap)
                pad_left = max(0, -start)
                pad_right = max(0, end - sig_len)
                slice_start = max(0, start)
                slice_end = min(sig_len, end)
                chunk = filtered[slice_start:slice_end]
                win = np.pad(chunk, ((pad_left, pad_right), (0, 0)), mode="edge")
            else:
                win = filtered[start:end]

            assert win.shape == (total_samples, 2), (
                f"Record {rec_id} beat {b_idx}: unexpected window shape {win.shape}"
            )

            has_prev_rr = b_idx > 0
            has_next_rr = b_idx < (len(beat_positions) - 1)
            prev_rr = float(rr_sec[b_idx - 1]) if has_prev_rr else (
                float(rr_sec[b_idx]) if has_next_rr else median_rr
            )
            next_rr = float(rr_sec[b_idx]) if has_next_rr else (
                float(rr_sec[b_idx - 1]) if has_prev_rr else median_rr
            )

            # Channels-first (C=2, T=252)
            all_windows.append(win.T.astype(np.float32))
            meta_rows.append(
                {
                    "sample_uid": len(meta_rows),
                    "record_id": rec_id,
                    "subject_id": subj_id,
                    "beat_idx_in_record": b_idx,
                    "sample_pos": samp_pos,
                    "orig_symbol": sym_str,
                    "aami_class": aami_cls,
                    "label_idx": label_to_idx[aami_cls],
                    "lead_0": lead_names[0],
                    "lead_1": lead_names[1],
                    "prev_rr_sec": prev_rr,
                    "next_rr_sec": next_rr,
                    "has_prev_rr": has_prev_rr,
                    "has_next_rr": has_next_rr,
                    "is_noisy_segment": bool(is_noisy),
                    "annotation_assisted": True,
                }
            )

    windows_arr = np.stack(all_windows, axis=0).astype(np.float32)
    metadata_df = pd.DataFrame(meta_rows)

    assert len(windows_arr) == len(metadata_df), "Window and metadata row count mismatch."
    assert np.all(np.isfinite(windows_arr)), "NaN or Inf found in segmented ECG windows."

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_win_path, windows_arr)
        metadata_df.to_csv(cache_meta_path, index=False)

    return SegmentationResult(
        windows=windows_arr,
        metadata=metadata_df,
        excluded_boundary_beats=excluded_boundary,
        excluded_paced_beats=excluded_paced,
        window_samples=total_samples,
        pre_samples=pre_samples,
        post_samples=post_samples,
    )
