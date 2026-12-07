"""Visualization utilities for training curves, confusion matrices, PR curves, and model comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve


def plot_training_history(
    history: List[Dict[str, Any]],
    experiment_tag: str,
    output_path: Path,
) -> Path:
    """Plot training vs validation loss and macro-F1 curves across epochs."""
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{experiment_tag} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(df["epoch"], df["train_macro_f1"], label="Train Macro-F1", marker="o", markersize=3)
    axes[1].plot(df["epoch"], df["val_macro_f1"], label="Val Macro-F1", marker="s", markersize=3)
    axes[1].plot(df["epoch"], df["val_balanced_accuracy"], label="Val Balanced Acc", linestyle="--")
    axes[1].set_title(f"{experiment_tag} — Macro-F1 & Balanced Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    cm_raw: np.ndarray,
    cm_norm: np.ndarray,
    class_names: List[str],
    title: str,
    output_path: Path,
) -> Path:
    """Plot side-by-side raw count and row-normalized confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    sns.heatmap(
        cm_raw,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} — Raw Counts")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} — Recall-Normalized")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    title: str,
    output_path: Path,
) -> Path:
    """Plot one-vs-rest Precision-Recall curves for all classes with support > 0."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for i, cls in enumerate(class_names):
        y_bin = (y_true == i).astype(np.int32)
        support = int(y_bin.sum())
        if support == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_bin, y_prob[:, i])
        ax.plot(rec, prec, linewidth=1.6, label=f"{cls} (n={support:,})")

    ax.set_title(f"{title} — One-vs-Rest Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    class_names: List[str],
    output_path: Path,
    title: str = "Model & Ablation Comparison",
) -> Path:
    """Plot Macro-F1, Balanced Accuracy, MCC, and per-class F1 across experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Overall metrics grouped bar chart
    overall_cols = ["macro_f1", "balanced_accuracy", "mcc", "weighted_f1"]
    avail_overall = [c for c in overall_cols if c in comparison_df.columns]
    melted_overall = comparison_df.melt(
        id_vars=["experiment"], value_vars=avail_overall, var_name="metric", value_name="score"
    )
    sns.barplot(data=melted_overall, x="experiment", y="score", hue="metric", ax=axes[0])
    axes[0].set_title(f"{title} — Overall Metrics")
    axes[0].set_xlabel("Experiment")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.25)

    # Per-class F1 comparison
    f1_cols = [f"{c}_f1" for c in class_names if f"{c}_f1" in comparison_df.columns]
    melted_f1 = comparison_df.melt(
        id_vars=["experiment"], value_vars=f1_cols, var_name="class_f1", value_name="score"
    )
    sns.barplot(data=melted_f1, x="experiment", y="score", hue="class_f1", ax=axes[1])
    axes[1].set_title(f"{title} — Per-Class F1-Score")
    axes[1].set_xlabel("Experiment")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
