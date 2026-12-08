"""Evaluation metrics, visualizations, traditional ML baselines, and experiment comparison."""

from src.evaluation.calibration import (
    apply_prior_calibration,
    compute_train_priors,
    tune_prior_calibration,
)
from src.evaluation.comparison import (
    metrics_to_comparison_row,
    run_traditional_ml_baselines,
    save_comparison_table,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_noise_and_exclusion_breakdown,
    compute_per_subject_metrics,
    format_metrics_summary,
)
from src.evaluation.plots import (
    plot_confusion_matrices,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_training_history,
)

__all__ = [
    "apply_prior_calibration",
    "compute_train_priors",
    "tune_prior_calibration",
    "compute_classification_metrics",
    "compute_noise_and_exclusion_breakdown",
    "compute_per_subject_metrics",
    "format_metrics_summary",
    "plot_confusion_matrices",
    "plot_model_comparison",
    "plot_precision_recall_curves",
    "plot_training_history",
    "metrics_to_comparison_row",
    "run_traditional_ml_baselines",
    "save_comparison_table",
]
