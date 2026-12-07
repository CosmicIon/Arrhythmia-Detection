"""Dataset exploration, integrity validation, and EDA artifact generation for MIT-BIH."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.annotation_mapping import (
    AAMI_5CLASS_NAMES,
    AAMI_CLASS_DESCRIPTIONS,
    MITBIH_SYMBOL_DESCRIPTIONS,
    classify_annotation_symbol,
    map_symbol_to_aami,
)
from src.data.dataset_loader import (
    discover_record_ids,
    load_record_signal_and_annotations,
    read_record_header,
    verify_record_triplets,
)


@dataclass
class ExplorationArtifacts:
    """Paths and summary DataFrames produced by dataset exploration."""

    dataset_summary_df: pd.DataFrame
    symbol_freq_df: pd.DataFrame
    aami_dist_df: pd.DataFrame
    per_record_aami_df: pd.DataFrame
    per_subject_aami_df: pd.DataFrame
    unknown_symbols: List[str]
    paced_records: List[str]
    unusual_records: List[str]
    output_files: Dict[str, Path]


def run_dataset_exploration(
    dataset_dir: Path,
    metrics_dir: Path,
    plots_dir: Path,
    config: Optional[Dict[str, Any]] = None,
    generate_plots: bool = True,
) -> ExplorationArtifacts:
    """Validate MIT-BIH files, inspect signals/annotations, and save EDA CSVs & plots."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = (config or {}).get("dataset", {})
    expected_fs = float(ds_cfg.get("expected_fs", 360))
    shared_groups = ds_cfg.get("shared_subject_groups", {"201": "201_202", "202": "201_202"})

    # 1. Discover recordings and verify .dat / .hea / .atr triplets
    record_ids = discover_record_ids(dataset_dir)
    triplet_df = verify_record_triplets(dataset_dir, record_ids)
    assert triplet_df["valid_triplet"].all(), "Some records are missing .dat/.hea/.atr files."

    summary_rows: List[Dict[str, Any]] = []
    symbol_counter: Counter = Counter()
    per_record_aami_rows: List[Dict[str, Any]] = []
    unusual_records: List[str] = []
    paced_records: List[str] = []

    # Track one representative raw example window per AAMI class for plotting
    class_examples: Dict[str, Dict[str, Any]] = {}

    for rec_id in record_ids:
        meta = read_record_header(dataset_dir, rec_id, shared_groups)
        signal, record, ann = load_record_signal_and_annotations(dataset_dir, rec_id)

        assert signal.shape[0] == meta.sig_len, (
            f"Record {rec_id}: signal length mismatch ({signal.shape[0]} vs {meta.sig_len})."
        )
        assert len(ann.sample) == len(ann.symbol), (
            f"Record {rec_id}: annotation sample/symbol length mismatch."
        )
        assert np.all(np.diff(ann.sample) >= 0), (
            f"Record {rec_id}: annotation sample indices are not non-decreasing."
        )

        # Inspect signal quality / unusual properties
        notes: List[str] = []
        if abs(meta.fs - expected_fs) > 1e-6:
            notes.append(f"unexpected_fs={meta.fs}")
        if meta.sig_names != ("MLII", "V1"):
            notes.append(f"leads={meta.sig_names}")
        if meta.sig_len != 650000:
            notes.append(f"sig_len={meta.sig_len}")
        if np.any(np.std(signal, axis=0) < 1e-6):
            notes.append("flat_channel_detected")

        rec_symbols = Counter(ann.symbol)
        symbol_counter.update(rec_symbols)

        rec_aami_counts = {cls: 0 for cls in AAMI_5CLASS_NAMES}
        non_beat_count = 0
        unknown_count = 0

        for idx, (sample_pos, sym) in enumerate(zip(ann.sample, ann.symbol)):
            aami = map_symbol_to_aami(sym, task_mode="5class")
            if aami is not None:
                rec_aami_counts[aami] += 1
                if (
                    aami not in class_examples
                    and 90 <= sample_pos
                    and sample_pos + 162 <= signal.shape[0]
                ):
                    class_examples[aami] = {
                        "record_id": rec_id,
                        "sample_pos": int(sample_pos),
                        "orig_symbol": sym,
                        "sig_names": meta.sig_names,
                        "window": signal[sample_pos - 90 : sample_pos + 162].copy(),
                    }
            else:
                kind = classify_annotation_symbol(sym)
                if kind == "known_non_beat":
                    non_beat_count += 1
                else:
                    unknown_count += 1

        paced_count = rec_symbols.get("/", 0) + rec_symbols.get("f", 0)
        if paced_count > 0:
            paced_records.append(rec_id)
            notes.append(f"paced_beats={paced_count}")

        if notes:
            unusual_records.append(f"{rec_id} ({'; '.join(notes)})")

        total_beats = sum(rec_aami_counts.values())
        summary_rows.append(
            {
                "record_id": rec_id,
                "subject_id": meta.subject_id,
                "fs_hz": meta.fs,
                "n_sig": meta.n_sig,
                "sig_len": meta.sig_len,
                "duration_sec": round(meta.duration_sec, 2),
                "lead_0": meta.sig_names[0],
                "lead_1": meta.sig_names[1] if len(meta.sig_names) > 1 else "",
                "sex": meta.sex or "unknown",
                "age": meta.age if meta.age is not None else np.nan,
                "total_annotations": len(ann.symbol),
                "total_aami_beats": total_beats,
                "non_beat_annotations": non_beat_count,
                "unknown_annotations": unknown_count,
                "has_paced_beats": paced_count > 0,
                "paced_beat_count": paced_count,
                "ch0_mean_mv": round(float(signal[:, 0].mean()), 4),
                "ch0_std_mv": round(float(signal[:, 0].std()), 4),
                "ch1_mean_mv": round(float(signal[:, 1].mean()), 4),
                "ch1_std_mv": round(float(signal[:, 1].std()), 4),
                "notes": "; ".join(notes),
            }
        )

        per_record_row: Dict[str, Any] = {
            "record_id": rec_id,
            "subject_id": meta.subject_id,
            "total_beats": total_beats,
        }
        for cls in AAMI_5CLASS_NAMES:
            per_record_row[cls] = rec_aami_counts[cls]
        per_record_aami_rows.append(per_record_row)

    dataset_summary_df = pd.DataFrame(summary_rows)
    per_record_aami_df = pd.DataFrame(per_record_aami_rows)
    per_subject_aami_df = (
        per_record_aami_df.groupby("subject_id", as_index=False)[
            ["total_beats"] + AAMI_5CLASS_NAMES
        ]
        .sum()
        .sort_values("subject_id")
        .reset_index(drop=True)
    )

    # Symbol frequency table
    total_ann_all = sum(symbol_counter.values())
    symbol_rows = []
    unknown_symbols = []
    for sym, count in symbol_counter.most_common():
        kind = classify_annotation_symbol(sym)
        if kind == "unknown":
            unknown_symbols.append(sym)
        symbol_rows.append(
            {
                "symbol": sym,
                "count": int(count),
                "percentage_all_annotations": round(100.0 * count / max(1, total_ann_all), 4),
                "category": kind,
                "aami_class": map_symbol_to_aami(sym, "5class") or "NON_BEAT",
                "description": MITBIH_SYMBOL_DESCRIPTIONS.get(sym, "Unknown / unmapped symbol"),
            }
        )
    symbol_freq_df = pd.DataFrame(symbol_rows)

    # Overall AAMI class distribution
    total_aami_beats = int(per_record_aami_df["total_beats"].sum())
    assert total_aami_beats > 100000, f"Expected ~109k AAMI beats, found {total_aami_beats}."
    aami_rows = []
    for cls in AAMI_5CLASS_NAMES:
        cnt = int(per_record_aami_df[cls].sum())
        n_records = int((per_record_aami_df[cls] > 0).sum())
        n_subjects = int((per_subject_aami_df[cls] > 0).sum())
        aami_rows.append(
            {
                "aami_class": cls,
                "description": AAMI_CLASS_DESCRIPTIONS[cls],
                "beat_count": cnt,
                "percentage": round(100.0 * cnt / max(1, total_aami_beats), 4),
                "num_records_present": n_records,
                "num_subjects_present": n_subjects,
            }
        )
    aami_dist_df = pd.DataFrame(aami_rows)

    # Save CSVs
    output_files: Dict[str, Path] = {}
    summary_csv = metrics_dir / "dataset_summary.csv"
    symbol_csv = metrics_dir / "annotation_symbol_frequencies.csv"
    aami_csv = metrics_dir / "aami_class_distribution.csv"
    per_rec_csv = metrics_dir / "per_record_class_distribution.csv"
    per_subj_csv = metrics_dir / "per_subject_class_distribution.csv"

    dataset_summary_df.to_csv(summary_csv, index=False)
    symbol_freq_df.to_csv(symbol_csv, index=False)
    aami_dist_df.to_csv(aami_csv, index=False)
    per_record_aami_df.to_csv(per_rec_csv, index=False)
    per_subject_aami_df.to_csv(per_subj_csv, index=False)

    output_files.update(
        {
            "dataset_summary_csv": summary_csv,
            "annotation_symbol_frequencies_csv": symbol_csv,
            "aami_class_distribution_csv": aami_csv,
            "per_record_class_distribution_csv": per_rec_csv,
            "per_subject_class_distribution_csv": per_subj_csv,
        }
    )

    if generate_plots:
        plot_paths = _generate_eda_plots(
            dataset_dir=dataset_dir,
            plots_dir=plots_dir,
            aami_dist_df=aami_dist_df,
            per_record_aami_df=per_record_aami_df,
            class_examples=class_examples,
            shared_groups=shared_groups,
        )
        output_files.update(plot_paths)

    return ExplorationArtifacts(
        dataset_summary_df=dataset_summary_df,
        symbol_freq_df=symbol_freq_df,
        aami_dist_df=aami_dist_df,
        per_record_aami_df=per_record_aami_df,
        per_subject_aami_df=per_subject_aami_df,
        unknown_symbols=unknown_symbols,
        paced_records=paced_records,
        unusual_records=unusual_records,
        output_files=output_files,
    )


def _generate_eda_plots(
    dataset_dir: Path,
    plots_dir: Path,
    aami_dist_df: pd.DataFrame,
    per_record_aami_df: pd.DataFrame,
    class_examples: Dict[str, Dict[str, Any]],
    shared_groups: Dict[str, str],
) -> Dict[str, Path]:
    """Create class distribution, per-record breakdown, raw ECG, and 5-class beat plots."""
    saved: Dict[str, Path] = {}

    # 1. Overall AAMI class distribution (log scale + counts)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    bars = ax.bar(aami_dist_df["aami_class"], aami_dist_df["beat_count"], color=colors)
    ax.set_yscale("log")
    ax.set_title("MIT-BIH AAMI 5-Class Beat Distribution (Log Scale)")
    ax.set_xlabel("AAMI Class")
    ax.set_ylabel("Beat Count (log scale)")
    for bar, (_, row) in zip(bars, aami_dist_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            f"{int(row['beat_count']):,}\n({row['percentage']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(top=aami_dist_df["beat_count"].max() * 3.0)
    fig.tight_layout()
    dist_path = plots_dir / "eda_aami_class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    saved["eda_aami_class_distribution"] = dist_path

    # 2. Per-record stacked bar chart
    fig, ax = plt.subplots(figsize=(15, 5.5))
    x = np.arange(len(per_record_aami_df))
    bottom = np.zeros(len(per_record_aami_df))
    for cls, color in zip(AAMI_5CLASS_NAMES, colors):
        vals = per_record_aami_df[cls].values
        ax.bar(x, vals, bottom=bottom, label=cls, color=color, width=0.8)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(per_record_aami_df["record_id"], rotation=90, fontsize=8)
    ax.set_title("Per-Record AAMI Heartbeat Class Distribution (48 MIT-BIH Recordings)")
    ax.set_xlabel("Recording ID")
    ax.set_ylabel("Heartbeat Count")
    ax.legend(title="AAMI Class", ncol=5, loc="upper right")
    fig.tight_layout()
    per_rec_plot = plots_dir / "eda_per_record_distribution.png"
    fig.savefig(per_rec_plot, dpi=150)
    plt.close(fig)
    saved["eda_per_record_distribution"] = per_rec_plot

    # 3. Raw ECG waveform + annotated heartbeat overlay (Record 200 has N and V beats)
    demo_rec = "200" if (dataset_dir / "200.dat").is_file() else per_record_aami_df["record_id"].iloc[0]
    sig, _, ann = load_record_signal_and_annotations(dataset_dir, demo_rec)
    meta = read_record_header(dataset_dir, demo_rec, shared_groups)
    start_samp, end_samp = 0, int(min(10 * meta.fs, sig.shape[0]))
    t_sec = np.arange(start_samp, end_samp) / meta.fs

    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
    for ch in range(2):
        axes[ch].plot(t_sec, sig[start_samp:end_samp, ch], color="#1f4e79", linewidth=0.9)
        axes[ch].set_ylabel(f"Ch {ch} ({meta.sig_names[ch]}, mV)")
        axes[ch].grid(alpha=0.25)

    mask = (ann.sample >= start_samp) & (ann.sample < end_samp)
    for samp, sym in zip(ann.sample[mask], np.array(ann.symbol)[mask]):
        aami = map_symbol_to_aami(str(sym), "5class")
        lbl = f"{sym} ({aami})" if aami else f"{sym} [non-beat]"
        col = "#c0392b" if aami in ("V", "S", "F") else ("#27ae60" if aami == "N" else "#7f8c8d")
        axes[0].axvline(samp / meta.fs, color=col, linestyle="--", alpha=0.5, linewidth=0.8)
        axes[0].text(
            samp / meta.fs,
            axes[0].get_ylim()[1] * 0.9,
            lbl,
            fontsize=7.5,
            rotation=45,
            ha="left",
            color=col,
        )
    axes[0].set_title(f"Raw ECG Waveform with Expert Annotations — Record {demo_rec} (First 10s)")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    raw_plot = plots_dir / "eda_raw_ecg_annotations.png"
    fig.savefig(raw_plot, dpi=150)
    plt.close(fig)
    saved["eda_raw_ecg_annotations"] = raw_plot

    # 4. Representative heartbeat examples from all five AAMI classes
    present_classes = [cls for cls in AAMI_5CLASS_NAMES if cls in class_examples]
    if present_classes:
        fig, axes = plt.subplots(len(present_classes), 2, figsize=(11, 2.3 * len(present_classes)), sharex=True)
        if len(present_classes) == 1:
            axes = np.expand_dims(axes, axis=0)
        t_win = (np.arange(252) - 90) / 360.0
        for row_idx, cls in enumerate(present_classes):
            ex = class_examples[cls]
            win = ex["window"]
            for ch in range(2):
                ax = axes[row_idx, ch]
                ax.plot(t_win, win[:, ch], linewidth=1.1, color="#2c3e50" if ch == 0 else "#8e44ad")
                ax.axvline(0.0, color="#e74c3c", linestyle=":", linewidth=0.9)
                ax.grid(alpha=0.25)
                lead_name = ex["sig_names"][ch] if ch < len(ex["sig_names"]) else f"Ch{ch}"
                if ch == 0:
                    ax.set_ylabel(f"Class {cls}\n({ex['orig_symbol']}, rec {ex['record_id']})\n{lead_name} (mV)", fontsize=8.5)
                else:
                    ax.set_ylabel(f"{lead_name} (mV)", fontsize=8.5)
        axes[0, 0].set_title("Channel 0 (252 samples: -0.25s to +0.45s)")
        axes[0, 1].set_title("Channel 1 (252 samples: -0.25s to +0.45s)")
        axes[-1, 0].set_xlabel("Time relative to R-peak annotation (s)")
        axes[-1, 1].set_xlabel("Time relative to R-peak annotation (s)")
        fig.suptitle("Representative Heartbeat Examples Across AAMI Classes", y=1.01, fontsize=12)
        fig.tight_layout()
        ex_plot = plots_dir / "eda_five_class_examples.png"
        fig.savefig(ex_plot, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved["eda_five_class_examples"] = ex_plot

    return saved
