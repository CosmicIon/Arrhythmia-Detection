"""Strict patient-independent (group-level) dataset splitting for MIT-BIH."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.annotation_mapping import get_class_names

# Classical de Chazal et al. (2004) DS1 / DS2 split (excludes paced 102, 104, 107, 217).
# NOTE: Original de Chazal puts 201 in DS1 and 202 in DS2, which violates strict
# subject independence because 201 and 202 come from the same patient.
# When enforcing subject independence, 202 is kept with 201 in DS1.
DE_CHAZAL_DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
DE_CHAZAL_DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]


@dataclass
class SplitResult:
    """Patient-independent index arrays and partition summaries."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_subjects: List[str]
    val_subjects: List[str]
    test_subjects: List[str]
    train_records: List[str]
    val_records: List[str]
    test_records: List[str]
    class_distribution_df: pd.DataFrame
    subject_class_presence_df: pd.DataFrame
    warnings: List[str]


def _score_partition(
    subj_counts: pd.DataFrame,
    train_subjs: List[str],
    val_subjs: List[str],
    test_subjs: List[str],
    class_names: List[str],
    target_ratios: Tuple[float, float, float],
) -> Tuple[int, float, float]:
    """Score a subject partition on class coverage, minority representation, and ratio alignment."""
    total_per_cls = subj_counts[class_names].sum(axis=0).values.astype(np.float64)
    global_props = total_per_cls / max(1.0, total_per_cls.sum())

    missing_classes = 0
    low_minority_penalty = 0.0
    prop_error = 0.0
    n_total_subjs = len(subj_counts)

    for split_name, subjs, target_r in (
        ("train", train_subjs, target_ratios[0]),
        ("val", val_subjs, target_ratios[1]),
        ("test", test_subjs, target_ratios[2]),
    ):
        sub_df = subj_counts.loc[subjs, class_names]
        cls_sums = sub_df.sum(axis=0).values.astype(np.float64)
        subj_presence = (sub_df > 0).sum(axis=0).values.astype(np.float64)

        for c_idx in range(len(class_names)):
            if total_per_cls[c_idx] > 0:
                if cls_sums[c_idx] == 0:
                    missing_classes += 1
                # Encourage each split to have >= target_r share of minority beats & >= 2 subjects
                expected_c = total_per_cls[c_idx] * target_r
                rel_gap = abs(cls_sums[c_idx] - expected_c) / max(1.0, expected_c)
                low_minority_penalty += 0.25 * rel_gap
                if split_name in ("val", "test") and subj_presence[c_idx] < 2:
                    low_minority_penalty += 1.0

        split_props = cls_sums / max(1.0, cls_sums.sum())
        prop_error += float(np.abs(split_props - global_props).sum())
        prop_error += 0.5 * abs((len(subjs) / max(1, n_total_subjs)) - target_r)

    return missing_classes, round(low_minority_penalty, 4), prop_error


def _split_patient_stratified(
    metadata: pd.DataFrame,
    class_names: List[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Find a reproducible, class-balanced, strictly patient-disjoint 3-way split."""
    subj_counts = (
        metadata.assign(_one=1)
        .pivot_table(
            index="subject_id",
            columns="aami_class",
            values="_one",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=class_names, fill_value=0)
    )
    subjects = sorted(str(s) for s in subj_counts.index.tolist())
    n_subjs = len(subjects)
    n_val = max(1, int(round(n_subjs * val_ratio)))
    n_test = max(1, int(round(n_subjs * test_ratio)))

    # Step 1: Try StratifiedGroupKFold-based candidate generation + seeded search
    rng = np.random.default_rng(seed)
    y = metadata["label_idx"].values
    groups = metadata["subject_id"].values

    best_score: Optional[Tuple[int, float, float]] = None
    best_split: Optional[Tuple[List[str], List[str], List[str]]] = None

    # Candidate A: StratifiedGroupKFold (~7 folds -> 1 fold test, 1 fold val, rest train)
    n_folds = max(3, min(n_subjs, int(round(1.0 / max(0.05, test_ratio)))))
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_subjects: List[List[str]] = []
    for _, val_idx in sgkf.split(np.zeros(len(y)), y, groups):
        fold_subjects.append(sorted(str(s) for s in metadata.iloc[val_idx]["subject_id"].unique().tolist()))

    if len(fold_subjects) >= 3:
        for t_fold in range(len(fold_subjects)):
            for v_fold in range(len(fold_subjects)):
                if t_fold == v_fold:
                    continue
                test_s = sorted(fold_subjects[t_fold])
                val_s = sorted(fold_subjects[v_fold])
                train_s = sorted(
                    s for s in subjects if s not in set(test_s) and s not in set(val_s)
                )
                score = _score_partition(
                    subj_counts,
                    train_s,
                    val_s,
                    test_s,
                    class_names,
                    (train_ratio, val_ratio, test_ratio),
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_split = (train_s, val_s, test_s)

    # Candidate B: Seeded group sampling (1000 trials) to optimize minority class coverage
    for _ in range(1000):
        perm = [str(s) for s in rng.permutation(subjects)]
        test_s = sorted(perm[:n_test])
        val_s = sorted(perm[n_test : n_test + n_val])
        train_s = sorted(perm[n_test + n_val :])
        score = _score_partition(
            subj_counts,
            train_s,
            val_s,
            test_s,
            class_names,
            (train_ratio, val_ratio, test_ratio),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_split = (train_s, val_s, test_s)

    assert best_split is not None
    return best_split


def _split_inter_patient_ds1_ds2(
    metadata: pd.DataFrame,
    class_names: List[str],
    ds1_val_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """De Chazal DS1/DS2 protocol with strict fix for shared subject 201/202."""
    warnings: List[str] = []
    avail_records = set(metadata["record_id"].unique())
    ds1_recs = set(DE_CHAZAL_DS1_RECORDS) & avail_records
    ds2_recs = set(DE_CHAZAL_DS2_RECORDS) & avail_records

    # Move 202 into DS1 if 201 and 202 share subject_id so no subject crosses DS1/DS2
    if "201" in ds1_recs and "202" in ds2_recs:
        ds2_recs.remove("202")
        ds1_recs.add("202")
        warnings.append(
            "Inter-patient DS1/DS2 protocol note: moved record 202 from DS2 to DS1 "
            "because 201 and 202 belong to the same patient (preventing subject leakage)."
        )

    ds1_subjs = sorted(
        metadata.loc[metadata["record_id"].isin(ds1_recs), "subject_id"].unique().tolist()
    )
    test_subjs = sorted(
        metadata.loc[metadata["record_id"].isin(ds2_recs), "subject_id"].unique().tolist()
    )

    # Split DS1 subjects into train and val using StratifiedGroupKFold / ratio
    ds1_meta = metadata[metadata["subject_id"].isin(ds1_subjs)].copy()
    subj_counts = (
        ds1_meta.assign(_one=1)
        .pivot_table(
            index="subject_id",
            columns="aami_class",
            values="_one",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=class_names, fill_value=0)
    )
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(ds1_subjs) * ds1_val_ratio)))
    best_score = None
    best_pair = None
    for _ in range(300):
        perm = list(rng.permutation(ds1_subjs))
        val_s = sorted(perm[:n_val])
        train_s = sorted(perm[n_val:])
        # Score 2-way split by reusing _score_partition with empty test penalty ignored
        t_sums = subj_counts.loc[train_s, class_names].sum(axis=0).values
        v_sums = subj_counts.loc[val_s, class_names].sum(axis=0).values
        missing = int((t_sums == 0).sum() + (v_sums == 0).sum())
        t_prop = t_sums / max(1.0, t_sums.sum())
        v_prop = v_sums / max(1.0, v_sums.sum())
        err = float(np.abs(t_prop - v_prop).sum())
        score = (missing, err)
        if best_score is None or score < best_score:
            best_score = score
            best_pair = (train_s, val_s)

    assert best_pair is not None
    return best_pair[0], best_pair[1], test_subjs, warnings


def create_patient_independent_split(
    metadata: pd.DataFrame,
    config: Dict[str, Any],
    save_path: Optional[Path] = None,
    verbose: bool = True,
) -> SplitResult:
    """Create and assert a strictly patient-disjoint train/val/test split."""
    ds_cfg = config.get("dataset", {})
    split_cfg = config.get("splitting", {})
    task_mode = ds_cfg.get("task_mode", "5class")
    class_names = get_class_names(task_mode)

    strategy = split_cfg.get("strategy", "patient_stratified")
    seed = int(split_cfg.get("seed", config.get("project", {}).get("seed", 42)))

    warnings: List[str] = []
    if strategy == "patient_stratified":
        train_ratio = float(split_cfg.get("train_ratio", 0.70))
        val_ratio = float(split_cfg.get("val_ratio", 0.15))
        test_ratio = float(split_cfg.get("test_ratio", 0.15))
        train_subjs, val_subjs, test_subjs = _split_patient_stratified(
            metadata=metadata,
            class_names=class_names,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
    elif strategy == "inter_patient_ds1_ds2":
        ds1_val_ratio = float(split_cfg.get("ds1_val_ratio", 0.20))
        train_subjs, val_subjs, test_subjs, ds_warnings = _split_inter_patient_ds1_ds2(
            metadata=metadata,
            class_names=class_names,
            ds1_val_ratio=ds1_val_ratio,
            seed=seed,
        )
        warnings.extend(ds_warnings)
    else:
        raise ValueError(f"Unknown splitting strategy: {strategy!r}")

    # Hard assertions against patient/subject leakage
    set_train, set_val, set_test = set(train_subjs), set(val_subjs), set(test_subjs)
    assert len(set_train & set_val) == 0, f"Subject overlap train/val: {set_train & set_val}"
    assert len(set_train & set_test) == 0, f"Subject overlap train/test: {set_train & set_test}"
    assert len(set_val & set_test) == 0, f"Subject overlap val/test: {set_val & set_test}"

    # Assert 201 and 202 never split across partitions if present
    subj_series = metadata["subject_id"].astype(str)
    train_idx = np.flatnonzero(subj_series.isin(set_train).values)
    val_idx = np.flatnonzero(subj_series.isin(set_val).values)
    test_idx = np.flatnonzero(subj_series.isin(set_test).values)

    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    assert len(np.intersect1d(val_idx, test_idx)) == 0

    train_records = sorted(metadata.iloc[train_idx]["record_id"].unique().tolist())
    val_records = sorted(metadata.iloc[val_idx]["record_id"].unique().tolist())
    test_records = sorted(metadata.iloc[test_idx]["record_id"].unique().tolist())

    if "201" in metadata["record_id"].values and "202" in metadata["record_id"].values:
        for name, recs in (("train", train_records), ("val", val_records), ("test", test_records)):
            if ("201" in recs) != ("202" in recs):
                raise AssertionError(
                    f"Data leakage detected: records 201 and 202 were separated in {name}!"
                )

    # Build partition class distribution tables
    dist_rows = []
    presence_rows = []
    for split_name, idxs, subjs in (
        ("train", train_idx, train_subjs),
        ("val", val_idx, val_subjs),
        ("test", test_idx, test_subjs),
    ):
        sub_df = metadata.iloc[idxs]
        counts = sub_df["aami_class"].value_counts().to_dict()
        total = len(sub_df)
        row: Dict[str, Any] = {"split": split_name, "num_subjects": len(subjs), "total_beats": total}
        pres_row: Dict[str, Any] = {"split": split_name, "num_subjects": len(subjs)}
        for cls in class_names:
            c = int(counts.get(cls, 0))
            row[cls] = c
            row[f"{cls}_pct"] = round(100.0 * c / max(1, total), 2)
            n_cls_subjs = int(
                sub_df.loc[sub_df["aami_class"] == cls, "subject_id"].nunique()
            )
            pres_row[f"{cls}_subjects"] = n_cls_subjs
            if c == 0:
                warnings.append(
                    f"Class {cls!r} has 0 beats in {split_name} split under strict patient independence."
                )
            else:
                if n_cls_subjs < 2:
                    warnings.append(
                        f"Class {cls!r} is represented by only {n_cls_subjs} independent subject in {split_name} split."
                    )
                if c < 20:
                    warnings.append(
                        f"Class {cls!r} has low beat support ({c} beats) in {split_name} split; interpret per-class metrics cautiously."
                    )
        dist_rows.append(row)
        presence_rows.append(pres_row)

    class_dist_df = pd.DataFrame(dist_rows)
    presence_df = pd.DataFrame(presence_rows)

    result = SplitResult(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_subjects=train_subjs,
        val_subjects=val_subjs,
        test_subjects=test_subjs,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        class_distribution_df=class_dist_df,
        subject_class_presence_df=presence_df,
        warnings=warnings,
    )

    if save_path is not None:
        save_split_assignment(result, save_path, strategy=strategy, seed=seed)

    if verbose:
        print(f"=== Patient-Independent Split ({strategy}, seed={seed}) ===")
        print(f"Train subjects ({len(train_subjs)}): {train_subjs}")
        print(f"Train records  ({len(train_records)}): {train_records}")
        print(f"Val subjects   ({len(val_subjs)}): {val_subjs}")
        print(f"Val records    ({len(val_records)}): {val_records}")
        print(f"Test subjects  ({len(test_subjs)}): {test_subjs}")
        print(f"Test records   ({len(test_records)}): {test_records}")
        print("\nClass distribution across partitions:")
        print(class_dist_df.to_string(index=False))
        print("\nIndependent subjects representing each class:")
        print(presence_df.to_string(index=False))
        if warnings:
            print("\nSplit Warnings / Limitations:")
            for w in warnings:
                print(f"  - {w}")

    return result


def save_split_assignment(
    split_result: SplitResult,
    save_path: Path,
    strategy: str,
    seed: int,
) -> Path:
    """Persist partition subject IDs, record IDs, and indices for exact reproducibility."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy": strategy,
        "seed": seed,
        "train_subjects": split_result.train_subjects,
        "val_subjects": split_result.val_subjects,
        "test_subjects": split_result.test_subjects,
        "train_records": split_result.train_records,
        "val_records": split_result.val_records,
        "test_records": split_result.test_records,
        "num_train_beats": int(len(split_result.train_idx)),
        "num_val_beats": int(len(split_result.val_idx)),
        "num_test_beats": int(len(split_result.test_idx)),
        "warnings": split_result.warnings,
    }
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return save_path
