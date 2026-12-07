"""Traditional ML baseline (E1) and unified experiment comparison utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.evaluation.metrics import compute_classification_metrics


def metrics_to_comparison_row(
    experiment_name: str,
    model_description: str,
    metrics: Dict[str, Any],
    class_names: List[str],
    split_name: str = "val",
) -> Dict[str, Any]:
    """Flatten a metrics dictionary into a single row for experiment comparison tables."""
    row: Dict[str, Any] = {
        "experiment": experiment_name,
        "model": model_description,
        "split": split_name,
        "accuracy": round(float(metrics["accuracy"]), 4),
        "balanced_accuracy": round(float(metrics["balanced_accuracy"]), 4),
        "macro_precision": round(float(metrics["macro_precision"]), 4),
        "macro_recall": round(float(metrics["macro_recall"]), 4),
        "macro_f1": round(float(metrics["macro_f1"]), 4),
        "weighted_f1": round(float(metrics["weighted_f1"]), 4),
        "mcc": round(float(metrics["mcc"]), 4),
        "macro_pr_auc": (
            round(float(metrics["macro_pr_auc"]), 4)
            if metrics.get("macro_pr_auc") is not None
            else np.nan
        ),
    }
    for cls in class_names:
        info = metrics["per_class"][cls]
        row[f"{cls}_support"] = info["support"]
        row[f"{cls}_f1"] = round(float(info["f1"]), 4) if info["f1"] is not None else np.nan
        row[f"{cls}_recall"] = round(float(info["recall"]), 4) if info["recall"] is not None else np.nan
        row[f"{cls}_precision"] = (
            round(float(info["precision"]), 4) if info["precision"] is not None else np.nan
        )
    return row


def run_traditional_ml_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    class_names: List[str],
    seed: int = 42,
    split_name: str = "val",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Train and evaluate E1 traditional ML baselines on scaled handcrafted features."""
    models = {
        "E1_RandomForest": (
            "Random Forest (balanced_subsample)",
            RandomForestClassifier(
                n_estimators=250,
                max_depth=18,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        "E1_LogisticRegression": (
            "Logistic Regression (balanced)",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=1.0,
                random_state=seed,
            ),
        ),
        "E1_LinearSVM": (
            "Linear SVM (balanced)",
            LinearSVC(
                class_weight="balanced",
                C=0.5,
                max_iter=3000,
                random_state=seed,
            ),
        ),
    }

    rows: List[Dict[str, Any]] = []
    all_metrics: Dict[str, Dict[str, Any]] = {}

    for exp_key, (desc, clf) in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_eval)
        y_prob = clf.predict_proba(X_eval) if hasattr(clf, "predict_proba") else None
        m = compute_classification_metrics(
            y_eval, y_pred, y_prob=y_prob, class_names=class_names
        )
        m["fitted_estimator"] = clf
        m["y_pred"] = y_pred
        m["y_prob"] = y_prob
        all_metrics[exp_key] = m
        rows.append(metrics_to_comparison_row(exp_key, desc, m, class_names, split_name=split_name))

    return pd.DataFrame(rows), all_metrics


def save_comparison_table(rows: List[Dict[str, Any]], output_csv: Path) -> pd.DataFrame:
    """Save consolidated experiment comparison CSV."""
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
