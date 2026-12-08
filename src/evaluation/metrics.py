"""Evaluation metrics and per-subject performance breakdown for imbalanced arrhythmia classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute comprehensive metrics reporting actual support and handling absent classes explicitly."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if class_names is None:
        n_cls = int(max(y_true.max(initial=0), y_pred.max(initial=0)) + 1)
        class_names = [str(i) for i in range(n_cls)]

    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    present_mask = supp > 0
    absent_classes = [class_names[i] for i in range(num_classes) if not present_mask[i]]

    # Compute macro metrics strictly over classes actually present in y_true
    macro_prec = float(np.mean(prec[present_mask])) if present_mask.any() else 0.0
    macro_rec = float(np.mean(rec[present_mask])) if present_mask.any() else 0.0
    macro_f1 = float(np.mean(f1[present_mask])) if present_mask.any() else 0.0
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw.astype(np.float64), np.maximum(row_sums, 1), out=np.zeros_like(cm_raw, dtype=np.float64))

    per_class: Dict[str, Dict[str, Any]] = {}
    pr_aucs: List[float] = []
    for i, cls_name in enumerate(class_names):
        cls_support = int(supp[i])
        pr_auc_val: Optional[float] = None
        if cls_support == 0:
            note = "Absent from split (cannot evaluate)"
            per_class[cls_name] = {
                "support": 0,
                "precision": None,
                "recall": None,
                "f1": None,
                "pr_auc": None,
                "note": note,
            }
            continue

        if y_prob is not None and y_prob.shape[1] == num_classes:
            y_bin = (y_true == i).astype(np.int32)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                pr_auc_val = float(average_precision_score(y_bin, y_prob[:, i]))
                pr_aucs.append(pr_auc_val)

        per_class[cls_name] = {
            "support": cls_support,
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "pr_auc": pr_auc_val,
            "note": "ok",
        }

    return {
        "total_samples": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "macro_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else None,
        "absent_classes": absent_classes,
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw,
        "confusion_matrix_normalized": cm_norm,
    }


def format_metrics_summary(metrics: Dict[str, Any], title: str = "Evaluation") -> str:
    """Format a readable report with overall metrics, per-class support, and absent-class warnings."""
    lines = [
        f"=== {title} (n={metrics['total_samples']:,}) ===",
        (
            f"Acc: {metrics['accuracy']:.4f} | BalAcc: {metrics['balanced_accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f} | Weighted-F1: {metrics['weighted_f1']:.4f} | "
            f"MCC: {metrics['mcc']:.4f}"
        ),
        "Per-class metrics:",
    ]
    for cls, info in metrics["per_class"].items():
        if info["support"] == 0:
            lines.append(f"  {cls}: support=0 — {info['note']}")
        else:
            pr_str = f"{info['pr_auc']:.4f}" if info["pr_auc"] is not None else "n/a"
            lines.append(
                f"  {cls}: support={info['support']:6d} | P={info['precision']:.4f} | "
                f"R={info['recall']:.4f} | F1={info['f1']:.4f} | PR-AUC={pr_str}"
            )
    if metrics["absent_classes"]:
        lines.append(f"Absent classes in split: {metrics['absent_classes']}")
    return "\n".join(lines)


def compute_per_subject_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    class_names: List[str],
) -> pd.DataFrame:
    """Compute accuracy, balanced accuracy, and macro-F1 per independent test subject."""
    rows = []
    df_tmp = pd.DataFrame(
        {"subject_id": subject_ids, "y_true": y_true, "y_pred": y_pred}
    )
    for subj_id, grp in df_tmp.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy()
        yp = grp["y_pred"].to_numpy()
        present_labels = sorted(np.unique(yt).tolist())
        f1_present = f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0)
        rows.append(
            {
                "subject_id": str(subj_id),
                "total_beats": int(len(grp)),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1_present_classes": float(f1_present),
                "present_classes": ",".join(class_names[i] for i in present_labels),
            }
        )
    return pd.DataFrame(rows)


def compute_noise_and_exclusion_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    test_meta: pd.DataFrame,
    class_names: List[str],
    exclude_record: str = "203",
) -> pd.DataFrame:
    """Compare test performance across Full Test, Clean (~=0), Noisy (~!=0), and No-203 subsets.

    Note: The Full Test row is the primary unbiased benchmark. Clean/Noisy and
    Excluding-203 rows are strictly diagnostic sensitivity analyses.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    has_noisy_col = "is_noisy_segment" in test_meta.columns
    noisy_mask = (
        test_meta["is_noisy_segment"].astype(bool).to_numpy()
        if has_noisy_col
        else np.zeros(len(test_meta), dtype=bool)
    )
    not_excluded_mask = test_meta["record_id"].astype(str).to_numpy() != str(exclude_record)

    subsets = [
        ("Full Test (All Subjects)", np.ones(len(y_true), dtype=bool)),
        ("Clean Segments Only (~=0)", ~noisy_mask),
        ("Noisy Segments Only (~!=0)", noisy_mask),
        (f"Diagnostic: Excluding Record {exclude_record}", not_excluded_mask),
    ]

    rows: List[Dict[str, Any]] = []
    for subset_name, mask in subsets:
        n_sub = int(mask.sum())
        if n_sub == 0:
            rows.append({"subset": subset_name, "num_beats": 0})
            continue
        yp_sub = y_prob[mask] if y_prob is not None else None
        m = compute_classification_metrics(
            y_true[mask], y_pred[mask], y_prob=yp_sub, class_names=class_names
        )
        row: Dict[str, Any] = {
            "subset": subset_name,
            "num_beats": n_sub,
            "accuracy": round(float(m["accuracy"]), 4),
            "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
            "macro_f1": round(float(m["macro_f1"]), 4),
            "weighted_f1": round(float(m["weighted_f1"]), 4),
            "mcc": round(float(m["mcc"]), 4),
        }
        for cls in class_names:
            info = m["per_class"][cls]
            row[f"{cls}_n"] = info["support"]
            row[f"{cls}_f1"] = round(float(info["f1"]), 4) if info["f1"] is not None else np.nan
        rows.append(row)

    return pd.DataFrame(rows)
