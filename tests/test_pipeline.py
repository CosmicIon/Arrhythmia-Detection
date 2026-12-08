"""Comprehensive unit and integration tests for the Multi-View ECG Arrhythmia pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.annotation_mapping import (
    AAMI_4CLASS_NAMES,
    AAMI_5CLASS_NAMES,
    classify_annotation_symbol,
    get_class_names,
    map_symbol_to_aami,
)
from src.data.dataset_loader import (
    discover_record_ids,
    get_subject_id,
    verify_record_triplets,
)
from src.data.preprocessing import ChannelNormalizer, apply_channel_policy, apply_ecg_filters
from src.data.segmentation import compute_window_geometry
from src.data.splitting import create_patient_independent_split
from src.features.cwt import CWTNormalizer, compute_cwt_for_batch, compute_cwt_scales
from src.features.handcrafted import (
    HandcraftedFeatureExtractor,
    extract_handcrafted_features,
    get_handcrafted_feature_names,
)


def test_aami_annotation_mapping_5class_and_4class():
    assert get_class_names("5class") == ["N", "S", "V", "F", "Q"]
    assert get_class_names("4class") == ["N", "S", "V", "F"]

    expected_5 = {
        "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
        "A": "S", "a": "S", "J": "S", "S": "S",
        "V": "V", "E": "V",
        "F": "F",
        "/": "Q", "f": "Q", "Q": "Q",
    }
    for sym, cls in expected_5.items():
        assert map_symbol_to_aami(sym, "5class") == cls
        assert classify_annotation_symbol(sym) == "aami_beat"

    # Non-beat annotations must return None
    for non_beat in ["+", "~", "|", "x", "!", "[", "]", '"']:
        assert map_symbol_to_aami(non_beat, "5class") is None
        assert map_symbol_to_aami(non_beat, "4class") is None
        assert classify_annotation_symbol(non_beat) == "known_non_beat"

    # 4-class mode excludes Q symbols
    for q_sym in ["/", "f", "Q"]:
        assert map_symbol_to_aami(q_sym, "4class") is None


def test_subject_grouping_201_202():
    assert get_subject_id("201") == "201_202"
    assert get_subject_id("202") == "201_202"
    assert get_subject_id("100") == "100"


def test_window_geometry_and_filtering():
    pre, post, total = compute_window_geometry(fs=360.0, pre_sec=0.25, post_sec=0.45)
    assert (pre, post, total) == (90, 162, 252)

    t = np.linspace(0, 10, 3600, endpoint=False)
    sig = np.stack(
        [np.sin(2 * np.pi * 10 * t) + 0.5, np.cos(2 * np.pi * 5 * t) - 0.3], axis=1
    )
    filtered = apply_ecg_filters(sig, fs=360.0, filter_cfg={"enabled": True})
    assert filtered.shape == sig.shape
    assert np.all(np.isfinite(filtered))

    # Channel policy check (record 114 swap)
    swapped, names = apply_channel_policy(sig, ("V5", "MLII"), policy="canonical_mlii_first")
    assert names == ("MLII", "V5")
    assert np.allclose(swapped[:, 0], sig[:, 1])


def test_normalizer_fit_transform_and_no_nans():
    rng = np.random.default_rng(7)
    train_win = rng.normal(loc=2.0, scale=3.0, size=(32, 2, 252)).astype(np.float32)
    val_win = rng.normal(loc=2.0, scale=3.0, size=(10, 2, 252)).astype(np.float32)

    norm = ChannelNormalizer(method="zscore").fit(train_win)
    train_scaled = norm.transform(train_win)
    val_scaled = norm.transform(val_win)
    assert train_scaled.shape == train_win.shape
    assert val_scaled.shape == val_win.shape
    assert np.all(np.isfinite(train_scaled))
    assert np.all(np.isfinite(val_scaled))
    assert abs(float(train_scaled[:, 0, :].mean())) < 0.1


def test_cwt_output_dimensions_and_normalizer():
    rng = np.random.default_rng(11)
    win = rng.normal(0.0, 1.0, size=(6, 2, 252)).astype(np.float32)
    scales, freqs = compute_cwt_scales(
        wavelet="cmor1.5-1.0", num_scales=32, min_freq_hz=1.0, max_freq_hz=45.0, fs=360.0
    )
    assert len(scales) == 32
    assert len(freqs) == 32

    cwt = compute_cwt_for_batch(
        win, scales=scales, wavelet="cmor1.5-1.0", fs=360.0, target_time_bins=126
    )
    assert cwt.shape == (6, 2, 32, 126)
    assert np.all(np.isfinite(cwt))

    cwt_norm = CWTNormalizer().fit(cwt, train_idx=np.array([0, 1, 2, 3]))
    scaled_sample = cwt_norm.transform_sample(cwt[4])
    assert scaled_sample.shape == (2, 32, 126)
    assert np.all(np.isfinite(scaled_sample))


def test_handcrafted_features_causal_and_offline():
    rng = np.random.default_rng(19)
    n = 12
    win = rng.normal(0.0, 1.0, size=(n, 2, 252)).astype(np.float32)
    meta = pd.DataFrame(
        {
            "record_id": ["100"] * 6 + ["101"] * 6,
            "subject_id": ["100"] * 6 + ["101"] * 6,
            "prev_rr_sec": rng.uniform(0.6, 1.0, size=n),
            "next_rr_sec": rng.uniform(0.6, 1.0, size=n),
        }
    )

    feats_off, names_off = extract_handcrafted_features(
        win, meta, pre_samples=90, fs=360.0, causal_only=False
    )
    feats_cau, names_cau = extract_handcrafted_features(
        win, meta, pre_samples=90, fs=360.0, causal_only=True
    )
    assert feats_off.shape == (n, len(names_off))
    assert feats_cau.shape == (n, len(names_cau))
    assert "next_rr_sec" in names_off
    assert "next_rr_sec" not in names_cau
    assert np.all(np.isfinite(feats_off))
    assert np.all(np.isfinite(feats_cau))

    scaler = HandcraftedFeatureExtractor().fit(feats_off[:8], names_off)
    out = scaler.transform(feats_off[8:])
    assert out.shape == (4, len(names_off))
    assert np.all(np.isfinite(out))


def test_group_splitting_keeps_subjects_and_201_202_disjoint():
    rows = []
    subjects = [f"{i}" for i in range(100, 118)] + ["201_202"]
    for s in subjects:
        recs = ["201", "202"] if s == "201_202" else [s]
        for r in recs:
            for k, cls in enumerate(["N", "N", "N", "S", "V", "F", "Q"]):
                rows.append(
                    {
                        "record_id": r,
                        "subject_id": s,
                        "aami_class": cls,
                        "label_idx": AAMI_5CLASS_NAMES.index(cls),
                    }
                )
    meta = pd.DataFrame(rows)
    cfg = {
        "dataset": {"task_mode": "5class"},
        "splitting": {"strategy": "patient_stratified", "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "seed": 42},
    }
    res = create_patient_independent_split(meta, cfg, verbose=False)
    assert set(res.train_subjects).isdisjoint(res.val_subjects)
    assert set(res.train_subjects).isdisjoint(res.test_subjects)
    assert set(res.val_subjects).isdisjoint(res.test_subjects)
    for recs in (res.train_records, res.val_records, res.test_records):
        assert ("201" in recs) == ("202" in recs)


def test_pytorch_models_losses_and_aligned_dataset():
    torch = pytest.importorskip("torch")
    from src.data.datasets import MultiViewECGDataset
    from src.models import build_model_from_config
    from src.training.losses import build_loss_fn, compute_class_weights

    cfg = {
        "models": {
            "cnn_1d": {"in_channels": 2, "base_channels": 16, "embedding_dim": 128, "dropout": 0.2, "use_se": True},
            "cnn_2d": {"in_channels": 2, "base_channels": 16, "embedding_dim": 128, "dropout": 0.2},
            "feature_mlp": {"hidden_dims": [64, 64], "embedding_dim": 64, "dropout": 0.2},
            "fusion": {"mode": "concat", "hidden_dim": 128, "dropout": 0.3},
        }
    }
    raw = np.random.randn(8, 2, 252).astype(np.float32)
    cwt = np.abs(np.random.randn(8, 2, 32, 126)).astype(np.float32)
    feat = np.random.randn(8, 40).astype(np.float32)
    labels = np.array([0, 0, 0, 1, 2, 3, 4, 0], dtype=np.int64)

    ds = MultiViewECGDataset(
        indices=np.arange(8),
        labels=labels,
        raw_windows=raw,
        cwt_scalograms=cwt,
        handcrafted_features=feat,
        augment=True,
        aug_cfg={"prob": 1.0, "amplitude_scale_range": [0.9, 1.1], "max_time_shift_samples": 4, "baseline_offset_std": 0.05},
    )
    item = ds[0]
    assert item["raw"].shape == (2, 252)
    assert item["cwt"].shape == (2, 32, 126)
    assert item["features"].shape == (40,)
    assert int(item["sample_idx"]) == 0

    batch = {
        "raw": torch.from_numpy(raw),
        "cwt": torch.from_numpy(cwt),
        "features": torch.from_numpy(feat),
    }

    for exp in ("E2", "E3", "E4", "E5", "E6"):
        model = build_model_from_config(exp, cfg, num_handcrafted_features=40, num_classes=5)
        out = model(batch)
        assert out.shape == (8, 5)
        assert torch.all(torch.isfinite(out))

    # Test gated and attention fusion modes
    for mode in ("gated", "attention"):
        cfg["models"]["fusion"]["mode"] = mode
        model = build_model_from_config("E6", cfg, num_handcrafted_features=40, num_classes=5)
        logits, details = model(batch, return_details=True)
        assert logits.shape == (8, 5)
        assert "fused_embedding" in details

    # Test class weights & loss functions (with label smoothing and logit adjustment)
    w = compute_class_weights(labels, num_classes=5, mode="inverse_sqrt", max_weight=3.0)
    assert w.shape == (5,)
    assert torch.all(w <= 3.0)
    for strat in ("none", "logit_adjust", "weighted_ce", "focal", "effective_num", "combined"):
        crit, _ = build_loss_fn(labels, 5, {"strategy": strat, "label_smoothing": 0.05}, torch.device("cpu"))
        loss = crit(logits, torch.from_numpy(labels))
        assert torch.isfinite(loss)


def test_sequence_context_model_and_calibration():
    torch = pytest.importorskip("torch")
    from src.evaluation.calibration import apply_prior_calibration, tune_prior_calibration
    from src.models.sequence_model import (
        BeatSequenceBiGRU,
        BeatSequenceDataset,
        build_within_record_sequence_map,
    )

    meta = pd.DataFrame(
        {
            "record_id": ["100"] * 6 + ["101"] * 5,
            "subject_id": ["100"] * 6 + ["101"] * 5,
            "label_idx": [0, 0, 1, 0, 2, 0, 0, 3, 0, 4, 0],
        }
    )
    seq_map = build_within_record_sequence_map(meta, window_radius=2, causal_only=False)
    assert seq_map.shape == (11, 5)
    # Record 100 (indices 0..5) must never reference record 101 (indices 6..10)
    assert np.all(seq_map[:6] <= 5)
    assert np.all(seq_map[6:] >= 6)

    embs = np.random.randn(11, 64).astype(np.float32)
    labels = meta["label_idx"].to_numpy(dtype=np.int64)
    seq_ds = BeatSequenceDataset(np.arange(11), seq_map, embs, labels, augment=True)
    assert seq_ds[0]["seq"].shape == (5, 64)

    batch_seq = torch.stack([seq_ds[i]["seq"] for i in range(4)], dim=0)
    model = BeatSequenceBiGRU(in_dim=64, hidden_dim=32, num_layers=2, num_classes=5, bidirectional=True)
    out = model({"seq": batch_seq})
    assert out.shape == (4, 5)
    assert torch.all(torch.isfinite(out))

    probs = np.array(
        [[0.7, 0.2, 0.05, 0.03, 0.02], [0.4, 0.4, 0.1, 0.05, 0.05], [0.2, 0.1, 0.6, 0.05, 0.05], [0.5, 0.1, 0.1, 0.25, 0.05], [0.3, 0.1, 0.1, 0.1, 0.4]],
        dtype=np.float32,
    )
    y_val = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    tau, priors, cal_m = tune_prior_calibration(probs, y_val, labels, ["N", "S", "V", "F", "Q"])
    assert 0.0 <= tau <= 1.0
    p_cal, prob_cal = apply_prior_calibration(probs, priors, tau=tau)
    assert p_cal.shape == (5,)
    assert np.allclose(prob_cal.sum(axis=1), 1.0, atol=1e-4)
    assert cal_m["macro_f1"] >= 0.0


def test_v4_denoising_dual_scale_and_noise_breakdown():
    torch = pytest.importorskip("torch")
    from src.data.datasets import MultiViewECGDataset
    from src.evaluation.metrics import compute_noise_and_exclusion_breakdown
    from src.models import build_model_from_config

    t = np.linspace(0, 10, 3600, endpoint=False)
    sig = np.stack(
        [
            np.sin(2 * np.pi * 12 * t) + 0.8 * np.sin(2 * np.pi * 0.2 * t) + 0.1 * np.sin(2 * np.pi * 60 * t),
            np.cos(2 * np.pi * 8 * t) - 0.5,
        ],
        axis=1,
    )
    den = apply_ecg_filters(
        sig,
        fs=360.0,
        filter_cfg={
            "enabled": True,
            "median_baseline": {"enabled": True, "win1_sec": 0.2, "win2_sec": 0.6},
            "lowcut_hz": 0.5,
            "highcut_hz": 50.0,
            "notch": {"enabled": True, "freq_hz": 60.0, "quality_factor": 30.0},
            "wavelet_denoise": {"enabled": True, "wavelet": "sym4", "level": 4, "threshold_scale": 0.45},
        },
    )
    assert den.shape == sig.shape
    assert np.all(np.isfinite(den))

    # Dual-scale 4-channel dataset + E6 forward pass
    raw = np.random.randn(6, 2, 252).astype(np.float32)
    cwt = np.abs(np.random.randn(6, 2, 32, 126)).astype(np.float32)
    feat = np.random.randn(6, 40).astype(np.float32)
    labels = np.array([0, 1, 2, 3, 4, 0], dtype=np.int64)
    ds = MultiViewECGDataset(
        np.arange(6),
        labels,
        raw_windows=raw,
        cwt_scalograms=cwt,
        handcrafted_features=feat,
        include_per_beat_norm=True,
        augment=True,
        aug_cfg={"prob": 1.0, "baseline_drift_std": 0.08, "emg_noise_std": 0.04},
    )
    item = ds[0]
    assert item["raw"].shape == (4, 252)

    cfg4 = {
        "models": {
            "cnn_1d": {"in_channels": 4, "base_channels": 16, "embedding_dim": 128, "dropout": 0.2, "use_se": True},
            "cnn_2d": {"in_channels": 2, "base_channels": 16, "embedding_dim": 128, "dropout": 0.2},
            "feature_mlp": {"hidden_dims": [64, 64], "embedding_dim": 64, "dropout": 0.2},
            "fusion": {"mode": "gated", "hidden_dim": 128, "dropout": 0.3},
        }
    }
    m = build_model_from_config("E6", cfg4, num_handcrafted_features=40, num_classes=5)
    out = m(
        {
            "raw": torch.stack([ds[i]["raw"] for i in range(4)]),
            "cwt": torch.stack([ds[i]["cwt"] for i in range(4)]),
            "features": torch.stack([ds[i]["features"] for i in range(4)]),
        }
    )
    assert out.shape == (4, 5)

    test_meta = pd.DataFrame(
        {
            "record_id": ["111", "111", "203", "203", "209", "210"],
            "is_noisy_segment": [False, True, False, True, False, True],
        }
    )
    y_pred = np.array([0, 1, 2, 0, 4, 0], dtype=np.int64)
    df_brk = compute_noise_and_exclusion_breakdown(
        labels, y_pred, None, test_meta, ["N", "S", "V", "F", "Q"], exclude_record="203"
    )
    assert len(df_brk) == 4
    assert list(df_brk["num_beats"]) == [6, 3, 3, 4]


def test_real_mitdb_triplets_if_present():
    repo_root = Path(__file__).resolve().parents[1]
    local_dir = repo_root / "data" / "raw" / "mit-bih-arrhythmia-database-1.0.0"
    if not local_dir.is_dir():
        pytest.skip("Local extracted MIT-BIH directory not present.")
    rec_ids = discover_record_ids(local_dir)
    assert len(rec_ids) == 48
    df = verify_record_triplets(local_dir, rec_ids)
    assert len(df) == 48
    assert df["valid_triplet"].all()
