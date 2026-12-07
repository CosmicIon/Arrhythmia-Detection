"""Validation-only prior threshold calibration for long-tail arrhythmia classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.metrics import compute_classification_metrics


def compute_train_priors(train_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute smoothed empirical class priors strictly from training labels."""
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    counts = np.maximum(counts, 1.0)
    return counts / counts.sum()


def apply_prior_calibration(
    y_prob: np.ndarray,
    train_priors: np.ndarray,
    tau: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adjust predicted probabilities by `log(p_c) - tau * log(pi_c)` and renormalize."""
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-8, 1.0)
    log_p = np.log(probs)
    log_pi = np.log(np.clip(np.asarray(train_priors, dtype=np.float64), 1e-8, 1.0))
    adj_logits = log_p - float(tau) * log_pi[None, :]
    # Softmax over adjusted logits for calibrated probabilities
    adj_logits = adj_logits - adj_logits.max(axis=1, keepdims=True)
    exp_l = np.exp(adj_logits)
    cal_probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    cal_pred = np.argmax(cal_probs, axis=1)
    return cal_pred, cal_probs.astype(np.float32)


def tune_prior_calibration(
    y_prob_val: np.ndarray,
    y_true_val: np.ndarray,
    train_labels: np.ndarray,
    class_names: List[str],
    tau_grid: Optional[List[float]] = None,
) -> Tuple[float, np.ndarray, Dict[str, Any]]:
    """Tune single scalar `tau` strictly on validation Macro-F1 (never touches test set)."""
    if tau_grid is None:
        tau_grid = [round(0.05 * k, 2) for k in range(0, 21)]  # 0.00 to 1.00

    priors = compute_train_priors(train_labels, num_classes=len(class_names))
    best_tau = 0.0
    best_f1 = -1.0
    best_metrics: Dict[str, Any] = {}

    for tau in tau_grid:
        y_pred_cal, y_prob_cal = apply_prior_calibration(y_prob_val, priors, tau=tau)
        m = compute_classification_metrics(
            y_true_val, y_pred_cal, y_prob=y_prob_cal, class_names=class_names
        )
        if float(m["macro_f1"]) > best_f1:
            best_f1 = float(m["macro_f1"])
            best_tau = float(tau)
            best_metrics = m

    return best_tau, priors, best_metrics
