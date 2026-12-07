"""MIT-BIH Arrhythmia Database discovery, WFDB loading, and integrity validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb

# Official 48 MIT-BIH Arrhythmia Database recording IDs
OFFICIAL_MITDB_RECORDS: Tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)

# Shared-subject mapping: records 201 and 202 are from the same male subject (age 68)
DEFAULT_SHARED_SUBJECT_GROUPS: Dict[str, str] = {
    "201": "201_202",
    "202": "201_202",
}


@dataclass(frozen=True)
class RecordMetadata:
    """Validated metadata for a single MIT-BIH WFDB recording."""

    record_id: str
    subject_id: str
    fs: float
    n_sig: int
    sig_len: int
    duration_sec: float
    sig_names: Tuple[str, ...]
    units: Tuple[str, ...]
    comments: Tuple[str, ...]
    sex: Optional[str]
    age: Optional[int]
    has_dat: bool
    has_hea: bool
    has_atr: bool


def get_subject_id(
    record_id: str,
    shared_subject_groups: Optional[Dict[str, str]] = None,
) -> str:
    """Map a recording ID to its unique subject/group ID."""
    mapping = (
        shared_subject_groups
        if shared_subject_groups is not None
        else DEFAULT_SHARED_SUBJECT_GROUPS
    )
    return mapping.get(str(record_id), str(record_id))


def discover_record_ids(dataset_dir: Path) -> List[str]:
    """Identify available MIT-BIH recording IDs from RECORDS or canonical WFDB files."""
    records_file = dataset_dir / "RECORDS"
    if records_file.is_file():
        lines = [
            line.strip()
            for line in records_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        # Exclude x_mitdb entries if any relative paths appear
        record_ids = [r for r in lines if "/" not in r and "\\" not in r]
        if record_ids:
            return record_ids

    # Fallback: discover *.dat stems in dataset_dir directly (non-recursive to skip x_mitdb)
    discovered = sorted(p.stem for p in dataset_dir.glob("*.dat") if p.stem.isdigit())
    if not discovered:
        raise FileNotFoundError(
            f"No MIT-BIH recording .dat files found directly in {dataset_dir}"
        )
    return discovered


def verify_record_triplets(
    dataset_dir: Path,
    record_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Verify .dat, .hea, and .atr file pairs exist and are non-empty for each record."""
    if record_ids is None:
        record_ids = discover_record_ids(dataset_dir)

    rows = []
    missing = []
    for rec_id in record_ids:
        dat_path = dataset_dir / f"{rec_id}.dat"
        hea_path = dataset_dir / f"{rec_id}.hea"
        atr_path = dataset_dir / f"{rec_id}.atr"
        has_dat = dat_path.is_file() and dat_path.stat().st_size > 0
        has_hea = hea_path.is_file() and hea_path.stat().st_size > 0
        has_atr = atr_path.is_file() and atr_path.stat().st_size > 0
        rows.append(
            {
                "record_id": rec_id,
                "has_dat": has_dat,
                "has_hea": has_hea,
                "has_atr": has_atr,
                "valid_triplet": has_dat and has_hea and has_atr,
            }
        )
        if not (has_dat and has_hea and has_atr):
            missing.append(rec_id)

    df = pd.DataFrame(rows)
    if missing:
        raise FileNotFoundError(
            f"Incomplete WFDB file triplets (.dat/.hea/.atr) for records: {missing} in {dataset_dir}"
        )
    return df


def _parse_demographics(comments: List[str]) -> Tuple[Optional[str], Optional[int]]:
    """Extract sex and age from MIT-BIH .hea comment lines (e.g., '69 M 1085 1629 x1')."""
    if not comments:
        return None, None
    first = comments[0].strip()
    match = re.match(r"^\s*(\d+|-?\d+)\s+([MF?])\b", first, re.IGNORECASE)
    if not match:
        return None, None
    age_raw, sex_raw = match.group(1), match.group(2).upper()
    try:
        age_val = int(age_raw)
        age = age_val if age_val > 0 else None
    except ValueError:
        age = None
    sex = sex_raw if sex_raw in ("M", "F") else None
    return sex, age


def read_record_header(
    dataset_dir: Path,
    record_id: str,
    shared_subject_groups: Optional[Dict[str, str]] = None,
) -> RecordMetadata:
    """Read WFDB header metadata without loading full waveform samples."""
    rec_path = str(dataset_dir / record_id)
    hdr = wfdb.rdheader(rec_path)
    sex, age = _parse_demographics(hdr.comments or [])
    return RecordMetadata(
        record_id=record_id,
        subject_id=get_subject_id(record_id, shared_subject_groups),
        fs=float(hdr.fs),
        n_sig=int(hdr.n_sig),
        sig_len=int(hdr.sig_len),
        duration_sec=float(hdr.sig_len) / float(hdr.fs),
        sig_names=tuple(hdr.sig_name or []),
        units=tuple(hdr.units or []),
        comments=tuple(hdr.comments or []),
        sex=sex,
        age=age,
        has_dat=(dataset_dir / f"{record_id}.dat").is_file(),
        has_hea=(dataset_dir / f"{record_id}.hea").is_file(),
        has_atr=(dataset_dir / f"{record_id}.atr").is_file(),
    )


def load_record_signal_and_annotations(
    dataset_dir: Path,
    record_id: str,
) -> Tuple[np.ndarray, wfdb.Record, wfdb.Annotation]:
    """Load physical ECG signals (N, C) as float64 and expert annotations from WFDB."""
    rec_path = str(dataset_dir / record_id)
    record = wfdb.rdrecord(rec_path)
    annotation = wfdb.rdann(rec_path, "atr")

    if record.p_signal is None:
        raise ValueError(f"Record {record_id} returned None physical signal.")

    signal = np.asarray(record.p_signal, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] < 2:
        raise ValueError(
            f"Record {record_id} expected 2 ECG channels, got shape {signal.shape}."
        )
    if not np.all(np.isfinite(signal)):
        raise ValueError(f"Record {record_id} contains NaN or Inf signal values.")

    return signal, record, annotation
