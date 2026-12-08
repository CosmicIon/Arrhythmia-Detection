"""End-to-end orchestrator CLI for MIT-BIH multi-view arrhythmia classification.

Works identically in Kaggle Notebooks and local GPU/CPU environments.
Supports running exploration, preprocessing/feature caching, imbalance comparisons,
E1-E6 ablation experiments, test-set final evaluation, and ZIP artifact packaging.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from src.data import (
    ChannelNormalizer,
    create_patient_independent_split,
    get_class_names,
    load_record_signal_and_annotations,
    plot_filtering_comparison,
    read_record_header,
    run_dataset_exploration,
    segment_all_recordings,
)
from src.data.datasets import MultiViewECGDataset
from src.data.preprocessing import apply_ecg_filters
from src.evaluation import (
    apply_prior_calibration,
    compute_classification_metrics,
    compute_noise_and_exclusion_breakdown,
    compute_per_subject_metrics,
    format_metrics_summary,
    metrics_to_comparison_row,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_training_history,
    run_traditional_ml_baselines,
    save_comparison_table,
    tune_prior_calibration,
)
from src.features import (
    CWTNormalizer,
    HandcraftedFeatureExtractor,
    extract_handcrafted_features,
    generate_or_load_cwt_memmap,
    plot_cwt_scalograms_by_class,
)
from src.models import (
    BeatSequenceBiGRU,
    BeatSequenceDataset,
    build_model_from_config,
    build_within_record_sequence_map,
    extract_multiview_embeddings,
)
from src.training import make_dataloaders, predict_loader, train_model
from src.utils import load_config, log_environment_info, resolve_project_paths, save_run_metadata, set_seed


def run_all(
    config_path: str | None = None,
    experiments: List[str] | None = None,
    epochs_override: int | None = None,
    imbalance_strategies: List[str] | None = None,
    eval_test_best: bool = True,
    package_zip: bool = True,
) -> Dict[str, Any]:
    """Execute the full validated MIT-BIH research pipeline."""
    cfg = load_config(config_path)
    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)

    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    env_info = log_environment_info()

    paths = resolve_project_paths(cfg)
    save_run_metadata(paths.logs_dir, cfg, extra={"hardware": env_info})

    task_mode = cfg["dataset"].get("task_mode", "5class")
    class_names = get_class_names(task_mode)

    # 1. Dataset Exploration & Validation
    print("\n[Stage 1] Dataset Exploration & Validation...")
    eda = run_dataset_exploration(
        dataset_dir=paths.dataset_dir,
        metrics_dir=paths.metrics_dir,
        plots_dir=paths.plots_dir,
        config=cfg,
        generate_plots=True,
    )
    print(f"Verified {len(eda.dataset_summary_df)} recordings | Unknown symbols: {eda.unknown_symbols}")

    # 2. Continuous Filtering & Beat Segmentation
    print("\n[Stage 2] Preprocessing & Heartbeat Segmentation...")
    demo_rec = "200" if (paths.dataset_dir / "200.dat").is_file() else eda.dataset_summary_df["record_id"].iloc[0]
    raw_sig, _, _ = load_record_signal_and_annotations(paths.dataset_dir, demo_rec)
    demo_meta = read_record_header(paths.dataset_dir, demo_rec)
    filt_sig = apply_ecg_filters(raw_sig, fs=demo_meta.fs, filter_cfg=cfg["preprocessing"]["filter"])
    plot_filtering_comparison(
        raw_sig, filt_sig, demo_meta.fs, demo_rec, demo_meta.sig_names,
        paths.plots_dir / "preprocessing_filter_comparison.png",
    )

    seg = segment_all_recordings(
        dataset_dir=paths.dataset_dir, config=cfg, cache_dir=paths.cache_dir, use_cache=True
    )
    print(f"Segmented {len(seg.windows):,} beats of shape {seg.windows.shape[1:]} (excluded {seg.excluded_boundary_beats} boundary beats)")

    # 3. Strict Patient-Independent Splitting
    print("\n[Stage 3] Patient-Independent Group Splitting...")
    split = create_patient_independent_split(
        metadata=seg.metadata,
        config=cfg,
        save_path=paths.metrics_dir / "split_assignment.json",
        verbose=True,
    )
    split.class_distribution_df.to_csv(paths.metrics_dir / "split_class_distribution.csv", index=False)

    # 4. Train-Only Normalization & Feature Extraction
    print("\n[Stage 4] Train-Only Normalization, Handcrafted Features & CWT Scalograms...")
    norm_cfg = cfg["preprocessing"]["normalization"]
    raw_normalizer = ChannelNormalizer(
        method=str(norm_cfg.get("method", "zscore")),
        clip_std=norm_cfg.get("clip_std"),
    ).fit(seg.windows[split.train_idx])
    raw_normalizer.save(paths.cache_dir / "raw_normalizer.json")

    hc_cfg = cfg["features"]["handcrafted"]
    X_feat_raw, feat_names = extract_handcrafted_features(
        windows=seg.windows,
        metadata=seg.metadata,
        pre_samples=seg.pre_samples,
        fs=float(cfg["dataset"]["expected_fs"]),
        causal_only=bool(hc_cfg.get("causal_only", False)),
        local_rr_window=int(hc_cfg.get("local_rr_window", 10)),
    )
    feat_scaler = HandcraftedFeatureExtractor(method=str(hc_cfg.get("normalize_method", "standard")))
    feat_scaler.fit(X_feat_raw[split.train_idx], feat_names)
    feat_scaler.save(paths.cache_dir / "handcrafted_scaler.json")
    X_feat_scaled = feat_scaler.transform(X_feat_raw)

    cwt_mmap, _, freqs_hz = generate_or_load_cwt_memmap(
        windows=seg.windows,
        cache_dir=paths.cache_dir,
        config=cfg,
        task_mode=task_mode,
    )
    cwt_normalizer = CWTNormalizer().fit(cwt_mmap, split.train_idx)
    cwt_normalizer.save(paths.cache_dir / "cwt_normalizer.json")
    plot_cwt_scalograms_by_class(
        cwt_mmap, seg.metadata, freqs_hz, class_names, paths.plots_dir / "eda_cwt_scalograms.png"
    )

    labels = seg.metadata["label_idx"].to_numpy(dtype=np.int64)
    train_labels = labels[split.train_idx]

    # 5. Imbalance Strategy Comparison (optional on E2/E6) or E1-E6 Comparison
    comparison_rows: List[Dict[str, Any]] = []
    val_results_by_exp: Dict[str, Dict[str, Any]] = {}

    run_exps = experiments or ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]

    if "E1" in run_exps:
        print("\n[Stage 5] Running E1: Traditional ML Baselines...")
        e1_df, e1_dict = run_traditional_ml_baselines(
            X_train=X_feat_scaled[split.train_idx],
            y_train=train_labels,
            X_eval=X_feat_scaled[split.val_idx],
            y_eval=labels[split.val_idx],
            class_names=class_names,
            seed=seed,
            split_name="val",
        )
        print(e1_df.to_string(index=False))
        comparison_rows.extend(e1_df.to_dict(orient="records"))
        val_results_by_exp.update(e1_dict)

    # PyTorch Datasets (train augmentation strictly train-only)
    aug_cfg = cfg["imbalance"].get("augmentation", {})
    use_dual_scale = bool(norm_cfg.get("include_per_beat_norm", False))
    train_ds = MultiViewECGDataset(
        indices=split.train_idx,
        labels=labels,
        raw_windows=seg.windows,
        cwt_scalograms=cwt_mmap,
        handcrafted_features=X_feat_scaled,
        raw_normalizer=raw_normalizer,
        cwt_normalizer=cwt_normalizer,
        include_per_beat_norm=use_dual_scale,
        augment=bool(aug_cfg.get("enabled", True)),
        aug_cfg=aug_cfg,
        seed=seed,
    )
    val_ds = MultiViewECGDataset(
        indices=split.val_idx,
        labels=labels,
        raw_windows=seg.windows,
        cwt_scalograms=cwt_mmap,
        handcrafted_features=X_feat_scaled,
        raw_normalizer=raw_normalizer,
        cwt_normalizer=cwt_normalizer,
        include_per_beat_norm=use_dual_scale,
        augment=False,
    )
    test_ds = MultiViewECGDataset(
        indices=split.test_idx,
        labels=labels,
        raw_windows=seg.windows,
        cwt_scalograms=cwt_mmap,
        handcrafted_features=X_feat_scaled,
        raw_normalizer=raw_normalizer,
        cwt_normalizer=cwt_normalizer,
        include_per_beat_norm=use_dual_scale,
        augment=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neural_exps = [e for e in run_exps if e in ("E2", "E3", "E4", "E5", "E6")]
    exp_descriptions = {
        "E2": "1D ResNet+SE (Raw ECG)",
        "E3": "2D ResNet (CWT Scalogram)",
        "E4": "Physiological Feature MLP",
        "E5": "2-Branch Fusion (1D + 2D)",
        "E6": f"3-Branch Fusion ({cfg['models']['fusion']['mode']})",
    }

    trained_models: Dict[str, tuple[torch.nn.Module, Any]] = {}
    val_loaders_by_exp: Dict[str, Any] = {}
    for exp in neural_exps:
        print(f"\n[Stage 6] Training {exp}: {exp_descriptions[exp]}...")
        set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
        train_loader, val_loader, test_loader = make_dataloaders(
            train_ds, val_ds, test_ds, train_labels, len(class_names), cfg
        )
        model = build_model_from_config(
            exp, cfg, num_handcrafted_features=len(feat_names), num_classes=len(class_names)
        )
        res = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            train_labels=train_labels,
            class_names=class_names,
            config=cfg,
            checkpoints_dir=paths.checkpoints_dir,
            experiment_tag=exp,
            device=device,
            verbose=True,
        )
        print(format_metrics_summary(res.val_metrics, f"{exp} Validation"))
        plot_training_history(res.history, exp, paths.plots_dir / f"{exp}_training_curves.png")
        plot_confusion_matrices(
            res.val_metrics["confusion_matrix_raw"],
            res.val_metrics["confusion_matrix_normalized"],
            class_names,
            f"{exp} (Val)",
            paths.plots_dir / f"{exp}_val_confusion.png",
        )
        comparison_rows.append(
            metrics_to_comparison_row(exp, exp_descriptions[exp], res.val_metrics, class_names, split_name="val")
        )
        val_results_by_exp[exp] = res.val_metrics
        trained_models[exp] = (model, test_loader)
        val_loaders_by_exp[exp] = val_loader

    # E7: Multi-Beat Sequence Context BiGRU over E6 fused embeddings + physiological features
    if "E7" in run_exps and "E6" in trained_models:
        seq_cfg = cfg.get("models", {}).get("sequence_context", {})
        if seq_cfg.get("enabled", True):
            print("\n[Stage 6B] Training E7: Multi-Beat Sequence Context BiGRU...")
            e6_model, _ = trained_models["E6"]
            full_eval_ds = MultiViewECGDataset(
                indices=np.arange(len(seg.windows), dtype=np.int64),
                labels=labels,
                raw_windows=seg.windows,
                cwt_scalograms=cwt_mmap,
                handcrafted_features=X_feat_scaled,
                raw_normalizer=raw_normalizer,
                cwt_normalizer=cwt_normalizer,
                include_per_beat_norm=use_dual_scale,
                augment=False,
            )
            e6_embs = extract_multiview_embeddings(
                e6_model,
                full_eval_ds,
                device=device,
                batch_size=int(cfg["training"].get("eval_batch_size", 512)),
                num_workers=0,
                use_amp=bool(cfg["training"].get("mixed_precision", True)),
            )
            seq_inputs = np.concatenate([e6_embs, X_feat_scaled], axis=1).astype(np.float32)
            seq_map = build_within_record_sequence_map(
                seg.metadata,
                window_radius=int(seq_cfg.get("window_radius", 5)),
                causal_only=bool(seq_cfg.get("causal_only", False)),
            )
            seq_tr_ds = BeatSequenceDataset(split.train_idx, seq_map, seq_inputs, labels, augment=True, seed=seed)
            seq_va_ds = BeatSequenceDataset(split.val_idx, seq_map, seq_inputs, labels, augment=False)
            seq_te_ds = BeatSequenceDataset(split.test_idx, seq_map, seq_inputs, labels, augment=False)

            seq_train_cfg = copy.deepcopy(cfg)
            seq_train_cfg["training"]["epochs"] = int(seq_cfg.get("epochs", 25))
            seq_tr_l, seq_va_l, seq_te_l = make_dataloaders(
                seq_tr_ds, seq_va_ds, seq_te_ds, train_labels, len(class_names), seq_train_cfg
            )
            e7_model = BeatSequenceBiGRU(
                in_dim=seq_inputs.shape[1],
                hidden_dim=int(seq_cfg.get("hidden_dim", 128)),
                num_layers=int(seq_cfg.get("num_layers", 2)),
                num_classes=len(class_names),
                dropout=float(seq_cfg.get("dropout", 0.35)),
                bidirectional=not bool(seq_cfg.get("causal_only", False)),
            )
            res_e7 = train_model(
                model=e7_model,
                train_loader=seq_tr_l,
                val_loader=seq_va_l,
                train_labels=train_labels,
                class_names=class_names,
                config=seq_train_cfg,
                checkpoints_dir=paths.checkpoints_dir,
                experiment_tag="E7_SeqBiGRU",
                device=device,
                verbose=True,
            )
            print(format_metrics_summary(res_e7.val_metrics, "E7_SeqBiGRU Validation"))
            plot_training_history(res_e7.history, "E7_SeqBiGRU", paths.plots_dir / "E7_training_curves.png")
            plot_confusion_matrices(
                res_e7.val_metrics["confusion_matrix_raw"],
                res_e7.val_metrics["confusion_matrix_normalized"],
                class_names,
                "E7_SeqBiGRU (Val)",
                paths.plots_dir / "E7_val_confusion.png",
            )
            comparison_rows.append(
                metrics_to_comparison_row(
                    "E7_SeqBiGRU",
                    "Multi-Beat Sequence BiGRU (E6 + RR Context)",
                    res_e7.val_metrics,
                    class_names,
                    split_name="val",
                )
            )
            val_results_by_exp["E7_SeqBiGRU"] = res_e7.val_metrics
            trained_models["E7_SeqBiGRU"] = (e7_model, seq_te_l)
            val_loaders_by_exp["E7_SeqBiGRU"] = seq_va_l

    # Optional imbalance strategy benchmark on E6 (or E2 if E6 not run)
    if imbalance_strategies:
        target_exp = "E6" if "E6" in neural_exps else (neural_exps[0] if neural_exps else "E2")
        for strat in imbalance_strategies:
            strat_cfg = copy.deepcopy(cfg)
            strat_cfg["imbalance"]["strategy"] = strat
            tag = f"{target_exp}_imb_{strat}"
            print(f"\n[Imbalance Benchmark] Training {tag}...")
            set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
            tr_l, va_l, _ = make_dataloaders(
                train_ds, val_ds, None, train_labels, len(class_names), strat_cfg
            )
            m_imb = build_model_from_config(
                target_exp, strat_cfg, num_handcrafted_features=len(feat_names), num_classes=len(class_names)
            )
            res_imb = train_model(
                model=m_imb,
                train_loader=tr_l,
                val_loader=va_l,
                train_labels=train_labels,
                class_names=class_names,
                config=strat_cfg,
                checkpoints_dir=paths.checkpoints_dir,
                experiment_tag=tag,
                device=device,
                verbose=True,
            )
            comparison_rows.append(
                metrics_to_comparison_row(tag, f"{target_exp} ({strat})", res_imb.val_metrics, class_names, split_name="val")
            )

    val_comp_df = save_comparison_table(comparison_rows, paths.metrics_dir / "val_experiment_comparison.csv")
    if not val_comp_df.empty:
        plot_model_comparison(val_comp_df, class_names, paths.plots_dir / "val_model_comparison.png", title="Validation Comparison")

    # 6. Held-Out Test Set Evaluation (ONLY after model selection!)
    test_summary = None
    if eval_test_best and trained_models:
        # Select best neural model by validation macro-F1
        best_exp = max(
            trained_models.keys(),
            key=lambda e: val_results_by_exp[e]["macro_f1"],
        )
        print(f"\n[Stage 7] Final Untouched Test Evaluation on Selected Model: {best_exp}...")
        best_model, test_loader = trained_models[best_exp]
        val_loader_best = val_loaders_by_exp[best_exp]

        # Tune single scalar prior-calibration tau strictly on validation Macro-F1
        vy_t, _, vy_prob, _ = predict_loader(
            best_model, val_loader_best, device=device, use_amp=bool(cfg["training"].get("mixed_precision", True))
        )
        best_tau, priors, val_cal_metrics = tune_prior_calibration(
            vy_prob, vy_t, train_labels, class_names
        )
        print(
            f"[Calibration] Validation-tuned prior tau={best_tau:.2f} | "
            f"val_mF1 raw={val_results_by_exp[best_exp]['macro_f1']:.4f} -> cal={val_cal_metrics['macro_f1']:.4f}"
        )

        ty_t, ty_p, ty_prob, t_idx = predict_loader(
            best_model, test_loader, device=device, use_amp=bool(cfg["training"].get("mixed_precision", True))
        )
        test_metrics = compute_classification_metrics(ty_t, ty_p, y_prob=ty_prob, class_names=class_names)
        print(format_metrics_summary(test_metrics, f"{best_exp} Final Held-Out Test (Uncalibrated)"))

        ty_p_cal, ty_prob_cal = apply_prior_calibration(ty_prob, priors, tau=best_tau)
        test_metrics_cal = compute_classification_metrics(
            ty_t, ty_p_cal, y_prob=ty_prob_cal, class_names=class_names
        )
        print(format_metrics_summary(test_metrics_cal, f"{best_exp} Final Held-Out Test (Val-Calibrated tau={best_tau:.2f})"))

        plot_confusion_matrices(
            test_metrics["confusion_matrix_raw"],
            test_metrics["confusion_matrix_normalized"],
            class_names,
            f"{best_exp} (Test)",
            paths.plots_dir / f"{best_exp}_test_confusion.png",
        )
        plot_precision_recall_curves(
            ty_t, ty_prob, class_names, f"{best_exp} (Test)",
            paths.plots_dir / f"{best_exp}_test_pr_curves.png",
        )

        # Save test predictions & per-subject breakdown
        test_meta = seg.metadata.iloc[t_idx].copy()
        test_meta["pred_idx"] = ty_p
        test_meta["pred_class"] = [class_names[i] for i in ty_p]
        test_meta["pred_cal_idx"] = ty_p_cal
        test_meta["pred_cal_class"] = [class_names[i] for i in ty_p_cal]
        for c_i, c_name in enumerate(class_names):
            test_meta[f"prob_{c_name}"] = ty_prob[:, c_i]
        test_meta.to_csv(paths.predictions_dir / f"{best_exp}_test_predictions.csv", index=False)

        subj_df = compute_per_subject_metrics(
            ty_t, ty_p, test_meta["subject_id"].to_numpy(), class_names
        )
        subj_df.to_csv(paths.metrics_dir / f"{best_exp}_test_per_subject.csv", index=False)
        print("\nPer-Subject Test Performance:")
        print(subj_df.to_string(index=False))

        noise_df = compute_noise_and_exclusion_breakdown(
            ty_t, ty_p, ty_prob, test_meta, class_names, exclude_record="203"
        )
        noise_df.to_csv(paths.metrics_dir / f"{best_exp}_test_noise_breakdown.csv", index=False)
        print("\nDiagnostic Breakdown (Full vs Clean vs Noisy vs Excluding 203):")
        print(noise_df.to_string(index=False))

        test_rows = [
            metrics_to_comparison_row(
                f"{best_exp}_TEST", exp_descriptions.get(best_exp, best_exp), test_metrics, class_names, split_name="test"
            ),
            metrics_to_comparison_row(
                f"{best_exp}_TEST_CAL_tau{best_tau:.2f}",
                f"{exp_descriptions.get(best_exp, best_exp)} (Val-Calibrated)",
                test_metrics_cal,
                class_names,
                split_name="test",
            ),
        ]
        save_comparison_table(test_rows, paths.metrics_dir / "final_test_metrics.csv")
        test_summary = test_metrics

    if package_zip:
        # Package metrics, plots, predictions, logs, and checkpoints (excluding huge raw memmap cache)
        zip_base = paths.working_root.parent / f"{paths.working_root.name}_artifacts"
        staging = paths.working_root / "_export_tmp"
        if staging.exists():
            shutil.rmtree(staging)
        for sub in ("checkpoints", "metrics", "plots", "predictions", "logs"):
            src_sub = paths.working_root / sub
            if src_sub.exists():
                shutil.copytree(src_sub, staging / sub)
        archive_path = shutil.make_archive(str(zip_base), "zip", root_dir=staging)
        shutil.rmtree(staging)
        print(f"\n[Export] Packaged artifacts ZIP: {archive_path}")

    return {
        "val_comparison": val_comp_df,
        "test_summary": test_summary,
        "working_root": str(paths.working_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-View ECG Arrhythmia Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Subset of experiments to run (e.g., E1 E2 E3 E4 E5 E6)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument(
        "--imbalance-compare",
        nargs="+",
        default=None,
        help="Optional imbalance strategies to benchmark (e.g., none weighted_ce weighted_sampler focal)",
    )
    parser.add_argument("--no-test", action="store_true", help="Skip held-out test evaluation")
    parser.add_argument("--no-zip", action="store_true", help="Skip ZIP packaging")
    args = parser.parse_args()

    run_all(
        config_path=args.config,
        experiments=args.experiments,
        epochs_override=args.epochs,
        imbalance_strategies=args.imbalance_compare,
        eval_test_best=not args.no_test,
        package_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
